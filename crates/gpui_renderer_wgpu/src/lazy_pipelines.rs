//! BUBBLE: pipelines de rendu créés à la demande et préchauffés hors du fil de l'UI.
//!
//! L'amont compilait ses neuf pipelines en série sur le fil de l'UI à la création de chaque
//! fenêtre : 450 ms sur une RTX 4070 SUPER, 1,2 s sur une Intel UHD, 3,3 à 4,4 s quand huit
//! comptes démarrent ensemble sur cette Intel (journaux de joueurs, 28/11). Ici, la création
//! ne compile plus rien : des fils de préchauffage prennent les pipelines dans l'ordre où les
//! premières images les demandent, et le fil qui dessine en a besoin avant eux le compile
//! lui-même (s'il n'est pas commencé) ou attend celui qui le compile. Aucun pipeline n'est
//! compilé deux fois, aucune image ne se dessine sans le sien, et le préchauffage les finit
//! all ahead of time to avoid runtime pipeline creation hitches.
//!
//! Générique sur ce qui est créé ([`Compile`]) pour que les essais tournent sans GPU.

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
};
#[cfg(not(target_family = "wasm"))]
use std::sync::{Mutex, atomic::AtomicUsize};

/// Ce qui crée l'objet d'une case. Appelé une fois par case au plus, sur n'importe quel fil.
pub(crate) trait Compile {
    type Output;
    /// Nom de la case, pour les journaux.
    fn name(&self, index: usize) -> &'static str;
    fn compile(&self, index: usize) -> Self::Output;
}

/// Cases créées à la demande, une fois chacune.
pub(crate) struct LazySet<S: Compile> {
    /// `Arc` : partagé avec les fils de préchauffage, qui peuvent survivre au propriétaire le
    /// temps de finir leur compilation en cours.
    shared: Arc<Shared<S>>,
}

struct Shared<S: Compile> {
    source: S,
    /// Une case par objet, allouée une fois à la création (taille connue seulement là : avec
    /// ou sans le pipeline du texte sous-pixel).
    slots: Box<[Slot<S::Output>]>,
    /// Le propriétaire est parti (fenêtre fermée, device perdu) : les fils ne prennent plus
    /// de nouvelle case.
    cancelled: AtomicBool,
    /// Relevé des compilations faites ou attendues par un autre fil que ceux du préchauffage.
    #[cfg(not(target_family = "wasm"))]
    caller: CallerCost,
}

struct Slot<T> {
    /// Pris par le fil qui compile la case : un seul la compile.
    claimed: AtomicBool,
    /// `None` : la compilation a paniqué, ce que `get` relance chez l'appelant.
    value: OnceLock<Option<T>>,
}

/// Cases compilées par un autre fil que le préchauffage, et son attente des fils, en
/// microsecondes : de quoi lire dans le journal du joueur ce que le fil de l'UI a payé.
#[cfg(not(target_family = "wasm"))]
#[derive(Default)]
struct CallerCost {
    compiled: std::sync::atomic::AtomicU32,
    compile_us: std::sync::atomic::AtomicU64,
    waited_us: std::sync::atomic::AtomicU64,
}

impl<S: Compile> LazySet<S> {
    /// `len` cases, aucune compilée.
    pub(crate) fn new(source: S, len: usize) -> Self {
        // Une allocation à la création de la fenêtre, jamais pendant une frame.
        let slots = (0..len)
            .map(|_| Slot {
                claimed: AtomicBool::new(false),
                value: OnceLock::new(),
            })
            .collect();
        Self {
            shared: Arc::new(Shared {
                source,
                slots,
                cancelled: AtomicBool::new(false),
                #[cfg(not(target_family = "wasm"))]
                caller: CallerCost::default(),
            }),
        }
    }

    pub(crate) fn source(&self) -> &S {
        &self.shared.source
    }

    /// L'objet de la case : déjà prêt, compilé ici si personne ne l'a commencé, sinon attendu.
    ///
    /// # Panics
    ///
    /// Si sa compilation a paniqué, ici ou sur un fil de préchauffage.
    pub(crate) fn get(&self, index: usize) -> &S::Output {
        let slot = &self.shared.slots[index];
        if let Some(Some(value)) = slot.value.get() {
            return value;
        }
        #[cfg(not(target_family = "wasm"))]
        let begin = std::time::Instant::now();
        let compiled_here = self.shared.run(index);
        #[cfg(not(target_family = "wasm"))]
        self.shared.caller.note(compiled_here, begin.elapsed());
        #[cfg(target_family = "wasm")]
        let _ = compiled_here;
        match slot.value.wait() {
            Some(value) => value,
            None => panic!(
                "GPU pipeline {} panicked while compiling",
                self.shared.source.name(index)
            ),
        }
    }

    /// Compile ici, dans l'ordre, chaque case de `order` que personne n'a commencée, et attend
    /// les autres. Pour un contexte qui ne compile que sur son fil (OpenGL, navigateur), et pour
    /// le préchauffage d'un device récupéré.
    pub(crate) fn compile_all(&self, order: &[usize]) {
        for &index in order {
            self.get(index);
        }
    }

    #[cfg(test)]
    fn is_ready(&self, index: usize) -> bool {
        self.shared.slots[index].value.get().is_some()
    }
}

#[cfg(not(target_family = "wasm"))]
impl<S> LazySet<S>
where
    S: Compile + Send + Sync + 'static,
    S::Output: Send + Sync + 'static,
{
    /// Lance jusqu'à `threads` fils qui compilent les cases de `order` dans l'ordre, chacun la
    /// suivante que personne n'a prise. Quand toutes les cases de `order` sont prêtes, `done`
    /// reçoit le relevé une fois (sauf si le propriétaire est parti entre-temps) : par le dernier
    /// fil qui finit, ou ici si aucun fil n'est lancé, après avoir tout compilé sur place comme
    /// [`Self::compile_all`]. Rend le nombre de fils lancés.
    pub(crate) fn prewarm(
        &self,
        order: &'static [usize],
        threads: usize,
        done: impl FnOnce(PrewarmReport) + Send + 'static,
    ) -> usize {
        self.prewarm_on(&mut OsThreads, order, threads, done)
    }

    fn prewarm_on<D: FnOnce(PrewarmReport) + Send + 'static>(
        &self,
        spawner: &mut impl Spawn,
        order: &'static [usize],
        threads: usize,
        done: D,
    ) -> usize {
        // Une part par fil et une pour cet appel, rendue après la boucle : aucun fil ne se croit
        // le dernier tant que tous ne sont pas lancés ou refusés, et un fil fini avant un refus
        // de l'OS ne laisse plus `done` sans personne pour l'appeler (revue 2026-11-29 0319, 9).
        let finish = Arc::new(Finish {
            left: AtomicUsize::new(threads + 1),
            spawned: AtomicUsize::new(0),
            done: Mutex::new(Some(done)),
            begin: std::time::Instant::now(),
        });
        let mut spawned = 0;
        for worker in 0..threads {
            let shared = Arc::clone(&self.shared);
            let finish_here = Arc::clone(&finish);
            let result = spawner.spawn(worker, move || {
                for &index in order {
                    if shared.cancelled.load(Ordering::Acquire) {
                        break;
                    }
                    shared.run(index);
                }
                // Dernier fil : les cases prises par le fil de l'UI peuvent être encore en
                // cours, on les attend ici, jamais chez lui.
                if finish_here.left.fetch_sub(1, Ordering::AcqRel) == 1 && shared.wait_all(order) {
                    finish_here.report(&shared);
                }
            });
            match result {
                Ok(()) => spawned += 1,
                Err(error) => {
                    log::error!("GPU pipeline warm-up thread refused: {error}");
                    // La part de cet appel reste due : jamais la dernière.
                    finish.left.fetch_sub(1, Ordering::AcqRel);
                }
            }
        }
        // Lu par le dernier fil après la part de cet appel, que `AcqRel` lui publie.
        finish.spawned.store(spawned, Ordering::Relaxed);
        if finish.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Sans fil, tout se compile ici, comme l'amont ; sinon les fils lancés ont tous fini
            // leur tour et chaque case est prise, il ne reste au plus qu'à l'attendre.
            let ready = if spawned == 0 {
                self.compile_all(order);
                true
            } else {
                self.shared.wait_all(order)
            };
            if ready {
                finish.report(&self.shared);
            }
        }
        spawned
    }
}

/// Partagé par les fils d'un préchauffage et son appel : le dernier qui finit appelle `done`.
#[cfg(not(target_family = "wasm"))]
struct Finish<D> {
    left: AtomicUsize,
    spawned: AtomicUsize,
    done: Mutex<Option<D>>,
    begin: std::time::Instant,
}

#[cfg(not(target_family = "wasm"))]
impl<D: FnOnce(PrewarmReport)> Finish<D> {
    fn report<S: Compile>(&self, shared: &Shared<S>) {
        let done = self
            .done
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(done) = done {
            let (caller_compiled, caller_compile_ms, caller_wait_ms) = shared.caller.read();
            done(PrewarmReport {
                threads: self.spawned.load(Ordering::Relaxed),
                elapsed: self.begin.elapsed(),
                caller_compiled,
                caller_compile_ms,
                caller_wait_ms,
            });
        }
    }
}

/// Lance un fil de préchauffage ; à part pour que les essais rejouent un refus de l'OS.
#[cfg(not(target_family = "wasm"))]
trait Spawn {
    fn spawn<F: FnOnce() + Send + 'static>(&mut self, worker: usize, run: F)
    -> std::io::Result<()>;
}

#[cfg(not(target_family = "wasm"))]
struct OsThreads;

#[cfg(not(target_family = "wasm"))]
impl Spawn for OsThreads {
    fn spawn<F: FnOnce() + Send + 'static>(
        &mut self,
        worker: usize,
        run: F,
    ) -> std::io::Result<()> {
        // Nom alloué une fois par fil, à la création de la fenêtre : lu dans les journaux et
        // les profileurs, qu'un nom statique ne distinguerait pas.
        std::thread::Builder::new()
            .name(format!("gpui-pipelines-{worker}"))
            .spawn(run)
            .map(drop)
    }
}

/// Relevé d'un préchauffage fini.
#[cfg(not(target_family = "wasm"))]
pub(crate) struct PrewarmReport {
    /// Fils lancés : moins que demandé si l'OS en a refusé, zéro si tout s'est compilé sur
    /// l'appelant.
    pub(crate) threads: usize,
    /// Du lancement des fils à la dernière case prête.
    pub(crate) elapsed: std::time::Duration,
    /// Cases compilées par les appelants de `get` (le fil de l'UI) avant les fils, et leur
    /// durée en millisecondes.
    pub(crate) caller_compiled: u32,
    pub(crate) caller_compile_ms: f64,
    /// Attente des appelants de `get` pour des cases que les fils compilaient, en millisecondes.
    pub(crate) caller_wait_ms: f64,
}

impl<S: Compile> Shared<S> {
    /// Attend chaque case de `order`. Rend `false` si le propriétaire part avant.
    #[cfg(not(target_family = "wasm"))]
    fn wait_all(&self, order: &[usize]) -> bool {
        for &index in order {
            if self.cancelled.load(Ordering::Acquire) {
                return false;
            }
            self.slots[index].value.wait();
        }
        true
    }

    /// Compile la case si personne ne l'a prise. Rend `true` si elle l'a été ici.
    fn run(&self, index: usize) -> bool {
        let slot = &self.slots[index];
        if slot.claimed.swap(true, Ordering::AcqRel) {
            return false;
        }
        // Une panique remplit quand même la case, sans quoi ceux qui l'attendent attendraient
        // toujours ; `get` la relance chez son appelant.
        let value =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.source.compile(index)))
                .ok();
        // INVARIANT: seul le fil qui a pris la case la remplit.
        let _ = slot.value.set(value);
        true
    }
}

#[cfg(not(target_family = "wasm"))]
impl CallerCost {
    fn note(&self, compiled_here: bool, spent: std::time::Duration) {
        let micros = u64::try_from(spent.as_micros()).unwrap_or(u64::MAX);
        if compiled_here {
            self.compiled.fetch_add(1, Ordering::Relaxed);
            self.compile_us.fetch_add(micros, Ordering::Relaxed);
        } else {
            self.waited_us.fetch_add(micros, Ordering::Relaxed);
        }
    }

    fn read(&self) -> (u32, f64, f64) {
        (
            self.compiled.load(Ordering::Relaxed),
            self.compile_us.load(Ordering::Relaxed) as f64 / 1000.,
            self.waited_us.load(Ordering::Relaxed) as f64 / 1000.,
        )
    }
}

impl<S: Compile> Drop for LazySet<S> {
    fn drop(&mut self) {
        self.shared.cancelled.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Mutex,
        atomic::{AtomicU32, AtomicUsize},
        mpsc,
    };

    /// Compte les compilations de chaque case ; la case `blocked` attend un signal.
    struct Counting {
        calls: Vec<AtomicU32>,
        blocked: Option<(usize, Mutex<mpsc::Receiver<()>>)>,
        panics_on: Option<usize>,
    }

    impl Counting {
        fn new(len: usize) -> Self {
            Self {
                calls: (0..len).map(|_| AtomicU32::new(0)).collect(),
                blocked: None,
                panics_on: None,
            }
        }
    }

    impl Compile for Counting {
        type Output = usize;
        fn name(&self, _index: usize) -> &'static str {
            "test"
        }
        fn compile(&self, index: usize) -> usize {
            self.calls[index].fetch_add(1, Ordering::SeqCst);
            if let Some((blocked, release)) = &self.blocked
                && *blocked == index
            {
                release.lock().unwrap().recv().unwrap();
            }
            if self.panics_on == Some(index) {
                panic!("compile failure");
            }
            index * 10
        }
    }

    /// Rien n'est compilé à la création ; une case demandée se compile sur place, une seule
    /// fois, et les autres restent à faire.
    #[test]
    fn a_slot_compiles_on_first_use_only() {
        let set = LazySet::new(Counting::new(3), 3);
        assert!(!set.is_ready(0) && !set.is_ready(1) && !set.is_ready(2));
        assert_eq!(*set.get(1), 10);
        assert_eq!(*set.get(1), 10);
        assert_eq!(set.source().calls[1].load(Ordering::SeqCst), 1);
        assert!(!set.is_ready(0) && !set.is_ready(2));
    }

    /// Le préchauffage compile toutes les cases de son ordre, une fois chacune même à plusieurs
    /// fils, puis appelle `done` une seule fois ; une case hors de l'ordre n'est pas compilée.
    #[test]
    fn prewarm_compiles_each_slot_once_then_reports() {
        static ORDER: [usize; 4] = [3, 0, 2, 1];
        let set = LazySet::new(Counting::new(5), 5);
        let (sender, done) = mpsc::channel();
        let spawned = set.prewarm(&ORDER, 3, move |_| sender.send(()).unwrap());
        assert_eq!(spawned, 3);
        done.recv().unwrap();
        let calls: Vec<u32> = set
            .source()
            .calls
            .iter()
            .map(|calls| calls.load(Ordering::SeqCst))
            .collect();
        assert_eq!(calls, [1, 1, 1, 1, 0]);
        // Les fils finissent après `done` : leur canal fermé dit qu'il n'est venu qu'une fois.
        assert!(done.recv().is_err());
        assert!(!set.is_ready(4));
    }

    /// Une case qu'un fil de préchauffage compile encore est attendue par `get`, pas recompilée.
    #[test]
    fn get_waits_for_a_slot_being_compiled_elsewhere() {
        static ORDER: [usize; 1] = [0];
        let (release, blocked) = mpsc::channel();
        let mut source = Counting::new(1);
        source.blocked = Some((0, Mutex::new(blocked)));
        let set = Arc::new(LazySet::new(source, 1));
        set.prewarm(&ORDER, 1, |_| {});
        while set.source().calls[0].load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        let started = Arc::new(AtomicUsize::new(0));
        let reader = {
            let set = Arc::clone(&set);
            let started = Arc::clone(&started);
            std::thread::spawn(move || {
                started.store(1, Ordering::SeqCst);
                *set.get(0)
            })
        };
        while started.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        release.send(()).unwrap();
        assert_eq!(reader.join().unwrap(), 0);
        assert_eq!(set.source().calls[0].load(Ordering::SeqCst), 1);
    }

    /// Une compilation qui panique sur un fil de préchauffage ne bloque pas ceux qui attendent
    /// la case : `get` relance la panique chez son appelant.
    #[test]
    fn a_panicking_compile_is_reported_to_the_caller() {
        static ORDER: [usize; 1] = [0];
        let mut source = Counting::new(1);
        source.panics_on = Some(0);
        let set = LazySet::new(source, 1);
        let (sender, done) = mpsc::channel();
        set.prewarm(&ORDER, 1, move |_| sender.send(()).unwrap());
        done.recv().unwrap();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| *set.get(0)));
        assert!(caught.is_err());
        assert_eq!(set.source().calls[0].load(Ordering::SeqCst), 1);
    }

    /// Lance les `accepted` premiers fils sur place (finis avant le suivant) et refuse les autres,
    /// comme un OS à court de fils.
    struct InlineThenRefuse {
        accepted: usize,
    }

    impl Spawn for InlineThenRefuse {
        fn spawn<F: FnOnce() + Send + 'static>(&mut self, _: usize, run: F) -> std::io::Result<()> {
            if self.accepted == 0 {
                return Err(std::io::Error::other("refused"));
            }
            self.accepted -= 1;
            run();
            Ok(())
        }
    }

    /// Revue 2026-11-29 0319, constat 9 : un fil fini avant que l'OS refuse les suivants, ou
    /// aucun fil lancé, et `done` vient quand même, une fois, chaque case compilée une fois.
    #[test]
    fn prewarm_reports_once_when_threads_are_refused() {
        static ORDER: [usize; 3] = [2, 0, 1];
        for accepted in 0..3 {
            let set = LazySet::new(Counting::new(3), 3);
            let (sender, reports) = mpsc::channel();
            let spawned = set.prewarm_on(
                &mut InlineThenRefuse { accepted },
                &ORDER,
                3,
                move |report| sender.send(report.threads).unwrap(),
            );
            assert_eq!(spawned, accepted);
            assert_eq!(reports.try_iter().collect::<Vec<_>>(), [accepted]);
            let calls: Vec<u32> = set
                .source()
                .calls
                .iter()
                .map(|calls| calls.load(Ordering::SeqCst))
                .collect();
            assert_eq!(calls, [1, 1, 1]);
        }
    }
}

//! Shared GPU device recovery authority.
//!
//! Un seul device sert à toutes les fenêtres et au jeu. Quand il est perdu :
//!
//! 1. le rappel de wgpu, sur le fil qui a touché l'erreur, note la génération perdue et
//!    réveille le fil de l'UI ([`report_lost`]) ;
//! 2. sur le fil de l'UI, l'autorité vide d'un coup tous les consommateurs inscrits : le
//!    contexte partagé, les ressources de chaque fenêtre (qu'elle dessine ou non : minimisée,
//!    cachée), les atlas, les textures du jeu, puis prévient le jeu. Sous Direct3D 12, la
//!    carte ne rend un device qu'une fois l'ancien entièrement lâché. Le dernier compteur de
//!    l'ancien device part au fil « GpuRecovery » ([`LostGpuHold`], [`retire_gpu_objects`]) :
//!    sa destruction prend 70 à 90 ms, jamais sur le fil de l'UI ;
//! 3. le fil « GpuRecovery » cherche un device hors du fil de l'UI (230 ms d'énumération et
//!    65 ms de création par essai, mesurées le 08/11) : la carte d'origine, exigée un temps,
//!    puis une autre, puis le retour à la carte d'origine (`machine`) ;
//! 4. le device créé est posé sur le fil de l'UI et annoncé au jeu ; chaque fenêtre refait ses
//!    ressources à son prochain dessin (`WgpuRenderer::follow_device`), sans attendre les
//!    autres.
//!
//! La génération en service ne change que dans [`pump`], sur le fil de l'UI, entre deux
//! frames : une image n'utilise qu'une génération.

mod machine;

pub(crate) use machine::{AdapterIdentity, Candidate, Choice, Purpose, Search, choose};
use machine::{Created, Machine, recovery_delay, return_delay};

use std::{
    cell::RefCell,
    mem::ManuallyDrop,
    rc::{Rc, Weak as RcWeak},
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use parking_lot::{Condvar, Mutex};

use crate::{
    GpuContext, WgpuAtlas, WgpuContext,
    wgpu_renderer::{PipelineRecipe, RendererShare, RendererState, warm_pipelines},
};

/// Rend la poignée d'affichage qu'une instance wgpu garde (celle d'une fenêtre de la
/// plateforme) : le fil de récupération crée une instance par essai.
pub(crate) type DisplaySource =
    Arc<dyn Fn() -> Box<dyn wgpu::wgt::WgpuHasDisplayHandle> + Send + Sync>;

/// Réveil du fil de l'UI, donné par la plateforme ([`set_recovery_waker`]).
type UiWaker = Arc<dyn Fn() + Send + Sync>;

/// Ce que les rappels de wgpu, le fil de récupération et le fil de l'UI se passent.
struct Shared {
    /// Quelque chose attend le fil de l'UI : [`pump`] ne coûte qu'une lecture sinon.
    pending: AtomicBool,
    /// Générations signalées perdues par les rappels de wgpu.
    lost: Mutex<Vec<u64>>,
    /// Device créé par le fil de récupération, en attente du fil de l'UI.
    created: Mutex<Option<CreatedDevice>>,
    job: Mutex<Job>,
    job_changed: Condvar,
    waker: Mutex<Option<UiWaker>>,
}

/// Ce que le fil de récupération doit chercher.
struct Job {
    search: Option<Search>,
    display: Option<DisplaySource>,
    /// Pipelines de la dernière fenêtre ouverte, que le fil compile avant de rendre un device.
    recipe: Option<PipelineRecipe>,
    /// Un fil de récupération tourne : il s'arrête quand il n'y a plus de recherche.
    thread_alive: bool,
    /// Fils de récupération finis par une panique, ou jamais lancés, depuis le dernier device
    /// posé : relancé tant qu'une recherche attend, [`MAX_THREAD_FAILURES`] fois au plus.
    thread_failures: u32,
    /// BUBBLE: ce qui tient encore un device perdu ou refusé, lâché par ce fil avant son essai
    /// suivant ([`retire_gpu_objects`]).
    retired: Vec<Box<dyn Send>>,
    /// BUBBLE: les anciens devices tenus par des poignées ([`LostGpuHold`]), de la fin de
    /// l'annonce de leur perte à leur dernier compteur ; un par perte.
    held: Vec<Held>,
    /// Délai au-delà duquel une poignée gardée est écrite au journal ([`HOLD_WARNING`]).
    hold_warning: Duration,
    /// Poignées signalées gardées trop longtemps, depuis le lancement.
    held_warnings: u32,
}

struct Held {
    generation: u64,
    since: Instant,
    /// Poignées prises par les rappels du jeu pendant l'annonce.
    holders: usize,
    warned: bool,
}

/// Au-delà, la récupération s'arrête avec une ligne d'erreur : un fil qui panique à chaque
/// essai ne doit pas relancer un fil par frame.
const MAX_THREAD_FAILURES: u32 = 3;

/// Une poignée de l'ancien device se lâche au tour suivant du fil de l'UI ; gardée au-delà,
/// elle bloque la récupération sous Direct3D 12 sans autre bruit.
const HOLD_WARNING: Duration = Duration::from_millis(1500);

struct CreatedDevice {
    search: u64,
    context: WgpuContext,
}

/// Jamais détruit, comme tout `static` : un device en attente à la fermeture du processus ne
/// touche pas aux variables locales d'un fil qui se termine (piège de `WgpuContext::new_headless`).
static SHARED: Shared = Shared {
    pending: AtomicBool::new(false),
    lost: Mutex::new(Vec::new()),
    created: Mutex::new(None),
    job: Mutex::new(Job {
        search: None,
        display: None,
        recipe: None,
        thread_alive: false,
        thread_failures: 0,
        retired: Vec::new(),
        held: Vec::new(),
        hold_warning: HOLD_WARNING,
        held_warnings: 0,
    }),
    job_changed: Condvar::new(),
    waker: Mutex::new(None),
};

/// La plateforme donne de quoi réveiller son fil de l'UI depuis un autre fil, pour qu'il
/// appelle [`pump_recovery`] même quand aucune fenêtre ne dessine. Sans réveil, l'autorité
/// n'avance qu'aux dessins des fenêtres.
pub fn set_recovery_waker(waker: impl Fn() + Send + Sync + 'static) {
    *SHARED.waker.lock() = Some(Arc::new(waker));
}

fn wake_ui() {
    // Copié hors du verrou : le réveil appelle la plateforme.
    let waker = SHARED.waker.lock().clone();
    if let Some(waker) = waker {
        waker();
    }
}

/// Le rappel de perte du device de `generation`, sur n'importe quel fil. Il ne fait que noter
/// et réveiller : wgpu l'appelle au milieu d'un de ses propres appels.
pub(crate) fn report_lost(generation: u64) {
    SHARED.lost.lock().push(generation);
    SHARED.pending.store(true, Ordering::Release);
    wake_ui();
}

/// Confie `objects` au fil « GpuRecovery », qui les lâche avant son essai suivant de création
/// d'un device. Pour ce qui tient encore un device perdu ou remplacé et revient au fil de
/// l'UI, comme le résultat tardif d'un travail de fond : lâché sur le fil de l'UI, le dernier
/// compteur d'un device Direct3D 12 l'arrête 70 à 90 ms, le temps de le détruire.
pub fn retire_gpu_objects(objects: impl Send + 'static) {
    SHARED.job.lock().retired.push(Box::new(objects));
    SHARED.job_changed.notify_all();
    ensure_thread();
}

/// BUBBLE: étape du fil « GpuRecovery » annoncée à la sonde de perte du device
/// ([`set_recovery_probe_for_loss_probe`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryProbeStage {
    /// Le device vient d'être créé ; ses pipelines ne sont pas encore préchauffés.
    Created,
    /// Pipelines préchauffés ; le device n'est pas encore remis au fil de l'UI.
    Warmed,
}

/// Le rappel de la sonde : l'étape, le device que le fil vient de créer, et `true` quand la
/// recherche est un retour à la carte d'origine (le jeu tourne alors sur une autre carte).
type RecoveryProbe = Arc<dyn Fn(RecoveryProbeStage, &crate::ExternalGpu, bool) + Send + Sync>;

static RECOVERY_PROBE: Mutex<Option<RecoveryProbe>> = Mutex::new(None);

/// BUBBLE: pose le rappel que le fil « GpuRecovery » appelle à chaque [`RecoveryProbeStage`]
/// d'un device qu'il crée, avant de le remettre au fil de l'UI. Un device n'est visible du
/// reste du programme qu'une fois posé : sans ce rappel, la sonde ne pourrait ni le perdre
/// avant sa pose, ni perdre la carte de repli à l'instant où un retour est prêt, ni retenir sa
/// remise le temps de lancer un travail du jeu. Le rappel tourne sur le fil « GpuRecovery » et
/// peut y attendre ; tant qu'il attend, ce fil ne lâche pas ce qu'on lui confie
/// ([`retire_gpu_objects`]) et ne surveille pas les poignées gardées.
///
/// For GPU device-loss probe tooling only (`--gpu-loss-probe`,
/// `bubble-app/src/gpu_loss_probe.rs`), son seul appelant : rien d'autre ne le pose, ni une
/// variable d'environnement, ni un argument que l'exe du joueur accepte hors de cette option.
/// Sans rappel posé, il est inactif par construction, et son coût est de deux lectures d'un
/// verrou libre par device créé, sur le fil « GpuRecovery ». Ne pas lui donner d'autre
/// appelant.
pub fn set_recovery_probe_for_loss_probe(
    probe: impl Fn(RecoveryProbeStage, &crate::ExternalGpu, bool) + Send + Sync + 'static,
) {
    *RECOVERY_PROBE.lock() = Some(Arc::new(probe));
}

/// Annonce `stage` à la sonde, si elle a posé son rappel.
fn announce_to_probe(stage: RecoveryProbeStage, context: &WgpuContext, search: &Search) {
    // Copié hors du verrou : le rappel de la sonde peut attendre.
    let probe = RECOVERY_PROBE.lock().clone();
    let Some(probe) = probe else {
        return;
    };
    let gpu = crate::ExternalGpu {
        // Les poignées du contexte neuf sont partagées avec la sonde.
        adapter: context.adapter.clone(),
        device: Arc::clone(&context.device),
        queue: Arc::clone(&context.queue),
        generation: context.generation(),
    };
    probe(stage, &gpu, search.purpose == Purpose::Return);
}

/// L'ancien device pendant l'annonce de sa perte ou de son remplacement
/// (`ExternalGpuEvent::Lost`). Un rappel du jeu qui diffère son travail le prend
/// ([`hold_lost_gpu`]) et le lâche une fois ses vues passées : le dernier compteur lâché confie
/// l'ancien device au fil « GpuRecovery ». Gardée au-delà de [`HOLD_WARNING`], elle est écrite
/// au journal, une fois.
#[derive(Clone)]
pub struct LostGpuHold {
    lost: Rc<LostGpu>,
}

struct LostGpu {
    generation: u64,
    old: Option<Box<dyn Send>>,
}

impl LostGpuHold {
    fn new(generation: u64, old: impl Send + 'static) -> Self {
        Self {
            lost: Rc::new(LostGpu {
                generation,
                old: Some(Box::new(old)),
            }),
        }
    }
}

impl Drop for LostGpu {
    fn drop(&mut self) {
        let mut job = SHARED.job.lock();
        job.held.retain(|held| held.generation != self.generation);
        if let Some(old) = self.old.take() {
            job.retired.push(old);
        }
        drop(job);
        SHARED.job_changed.notify_all();
        ensure_thread();
    }
}

/// Fin de l'annonce de la perte. Sans rappel qui l'a prise, la poignée part tout de suite au
/// fil de récupération ; sinon ce fil surveille qu'elle soit lâchée à temps.
fn hold_announced(hold: LostGpuHold) {
    // La poignée de l'annonce, plus une par rappel qui l'a prise (et celle de l'autorité quand
    // un renderer n'a pas encore lâché ses ressources).
    let holders = Rc::strong_count(&hold.lost) - 1;
    if holders > 0 {
        SHARED.job.lock().held.push(Held {
            generation: hold.lost.generation,
            since: Instant::now(),
            holders,
            warned: false,
        });
        SHARED.job_changed.notify_all();
        ensure_thread();
    }
}

/// Instant où la prochaine poignée gardée sera écrite au journal, s'il en reste une à écrire.
fn held_warning_at(job: &Job) -> Option<Instant> {
    job.held
        .iter()
        .filter(|held| !held.warned)
        .map(|held| held.since + job.hold_warning)
        .min()
}

/// Une poignée gardée au-delà du délai bloque la récupération sous Direct3D 12, sans autre
/// bruit : une ligne par perte.
fn warn_if_held(job: &mut Job) {
    let delay = job.hold_warning;
    let mut warned = 0;
    for held in &mut job.held {
        if held.warned || held.since.elapsed() < delay {
            continue;
        }
        held.warned = true;
        warned += 1;
        log::warn!(
            "GPU device {} still held {} ms after its loss by {} LostGpuHold (game callbacks, \
             or a window busy at the loss): Direct3D 12 gives no new device until released",
            held.generation,
            held.since.elapsed().as_millis(),
            held.holders
        );
    }
    job.held_warnings += warned;
}

thread_local! {
    /// L'ancien device, le temps de l'annonce de sa perte : vide hors de [`pump`].
    static LOST_HOLD: RefCell<Option<LostGpuHold>> = const { RefCell::new(None) };
}

/// La poignée posée le temps de l'annonce de la perte : l'emplacement est vidé même si un
/// rappel du jeu panique, sinon il tiendrait l'ancien device sur le fil de l'UI.
struct AnnouncedHold;

impl AnnouncedHold {
    fn fill(hold: Option<LostGpuHold>) -> Self {
        LOST_HOLD.with(|slot| *slot.borrow_mut() = hold);
        Self
    }

    fn take(self) -> Option<LostGpuHold> {
        LOST_HOLD.with(|slot| slot.borrow_mut().take())
    }
}

impl Drop for AnnouncedHold {
    fn drop(&mut self) {
        let hold = LOST_HOLD.with(|slot| slot.borrow_mut().take());
        drop(hold);
    }
}

/// Un renderer emprunté pendant la perte lâche ses ressources à un passage suivant : l'autorité
/// tient la poignée jusque-là, pour que le dernier compteur ne tombe pas sur le fil de l'UI.
fn keep_while_release_pending(hold: &LostGpuHold) {
    AUTHORITY.with(|authority| {
        if let Ok(mut authority) = authority.try_borrow_mut()
            && authority.release_pending
        {
            authority.pending_hold = Some(hold.clone());
        }
    });
}

/// Pendant l'annonce de `ExternalGpuEvent::Lost`, de quoi tenir l'ancien device jusqu'à ce que
/// le jeu ait lâché ce qu'il a créé avec ; `None` hors de cette annonce.
pub fn hold_lost_gpu() -> Option<LostGpuHold> {
    LOST_HOLD.with(|hold| hold.borrow().clone())
}

/// BUBBLE: une vraie perte du device (pas un retour à la carte d'origine), pour le rapport
/// automatique de Bubble : sa génération et, sous Direct3D 12, le motif natif
/// (`GetDeviceRemovedReason`, `DXGI_ERROR_DEVICE_HUNG`, `DEVICE_RESET`, `E_OUTOFMEMORY`), lu avant
/// que le device ne soit lâché. `Copy` : deux nombres.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceLoss {
    pub generation: u64,
    /// HRESULT du retrait, `None` hors Direct3D 12 ou device non retiré.
    pub removed_reason: Option<i32>,
}

thread_local! {
    /// BUBBLE: la dernière perte, posée par [`pump`] avant l'annonce `Lost`, prise par le jeu.
    static LAST_LOSS: std::cell::Cell<Option<DeviceLoss>> = const { std::cell::Cell::new(None) };
}

/// BUBBLE: la perte que l'annonce `ExternalGpuEvent::Lost` en cours signale, une fois ; `None`
/// pour un remplacement (retour à la carte d'origine). Sur le fil de l'UI.
pub fn take_device_loss() -> Option<DeviceLoss> {
    LAST_LOSS.with(std::cell::Cell::take)
}

/// BUBBLE: le motif natif du retrait d'un device Direct3D 12, lu sur le device perdu encore tenu.
#[cfg(target_os = "windows")]
fn removed_reason(context: &WgpuContext) -> Option<i32> {
    // SAFETY: lecture du device Direct3D 12 que wgpu garde vivant ; la poignée ne sort pas d'ici.
    let device = unsafe { context.device.as_hal::<wgpu::hal::api::Dx12>() }?;
    // SAFETY: appel COM sans argument sur une interface valide ; `Err` porte le motif du retrait.
    unsafe { device.raw_device().GetDeviceRemovedReason() }
        .err()
        .map(|error| error.code().0)
}

#[cfg(not(target_os = "windows"))]
fn removed_reason(_: &WgpuContext) -> Option<i32> {
    None
}

/// État d'un renderer inscrit, pour [`recovery_report`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RendererReport {
    /// Génération de ses ressources ; zéro s'il n'en a pas.
    pub generation: u64,
    /// Il tient des ressources GPU (surface, pipelines).
    pub has_resources: bool,
    /// Frames présentées depuis qu'il a ces ressources.
    pub presented: u64,
}

/// Où en est la récupération, pour la sonde de perte du device et les rapports.
#[derive(Clone, Debug, Default)]
pub struct RecoveryReport {
    /// Génération en service ; `None` avant la première fenêtre et pendant une récupération.
    pub generation: Option<u64>,
    /// Pertes signalées (une par génération perdue).
    pub losses: u32,
    /// Devices posés après une perte ou pour un retour.
    pub installed: u32,
    /// Retours à la carte d'origine.
    pub returns: u32,
    /// BUBBLE: devices refusés à la pose parce que perdus avant d'entrer en service.
    pub stillborn: u32,
    /// BUBBLE: devices refusés à la pose parce qu'arrivés pour une recherche abandonnée (un
    /// device à la fois perdu et d'une recherche abandonnée compte dans `stillborn`). Un device
    /// que le fil « GpuRecovery » lâche lui-même, sa recherche abandonnée pendant l'essai,
    /// n'arrive jamais à la pose et n'est compté nulle part.
    pub abandoned: u32,
    /// Carte du device en service, ou du dernier.
    pub adapter: String,
    /// Carte du premier device.
    pub original_adapter: String,
    /// Une recherche est en cours (récupération, ou retour à la carte d'origine).
    pub searching: bool,
    /// Durée de la dernière récupération, de la perte signalée au device posé.
    pub last_recovery_ms: Option<u64>,
    pub renderers: Vec<RendererReport>,
}

struct Authority {
    machine: Machine,
    /// Contexte partagé des fenêtres, celui de la plateforme.
    context: Option<GpuContext>,
    renderers: Vec<RcWeak<RendererShare>>,
    atlases: Vec<Weak<WgpuAtlas>>,
    /// Un renderer était emprunté quand il fallait le vider (appel réentrant de la
    /// plateforme) : nouvel essai au passage suivant.
    release_pending: bool,
    /// BUBBLE: la poignée de l'ancien device, tenue tant que `release_pending`.
    pending_hold: Option<LostGpuHold>,
    lost_at: Option<Instant>,
    /// Un device perdu avant sa pose a déjà été écrit au journal pour cette récupération.
    stillborn_reported: bool,
    report: RecoveryReport,
}

thread_local! {
    /// Jamais détruit en fin de fil : il tient le contexte, donc la file de commandes, qui lit
    /// des variables locales au fil en se détruisant (même piège que le registre de
    /// `external`).
    static AUTHORITY: ManuallyDrop<RefCell<Authority>> = ManuallyDrop::new(RefCell::new(Authority {
        machine: Machine::new(),
        context: None,
        renderers: Vec::new(),
        atlases: Vec::new(),
        release_pending: false,
        pending_hold: None,
        lost_at: None,
        stillborn_reported: false,
        report: RecoveryReport::default(),
    }));
}

/// Ce que [`pump`] fait une fois l'autorité relâchée : les rappels du jeu peuvent alors
/// rappeler ce module.
enum Announce {
    /// Le device est perdu ou remplacé, avec l'ancien contexte des fenêtres, tenu le temps de
    /// l'annonce au jeu ([`LostGpuHold`]).
    Lost(Option<WgpuContext>),
    Ready(WgpuContext),
    /// Un device refusé, lâché sur le fil de récupération.
    Retire(WgpuContext),
    /// La recherche suivante, donnée au fil de récupération après l'annonce de la perte.
    Search(Option<Search>),
}

/// Inscrit un renderer et son atlas auprès de l'autorité, avec le contexte qu'ils partagent.
/// `display` et `recipe` servent au fil de récupération : poignée d'affichage de ses instances,
/// pipelines à préchauffer.
pub(crate) fn attach(
    gpu_context: &GpuContext,
    display: DisplaySource,
    share: &Rc<RendererShare>,
    atlas: &Arc<WgpuAtlas>,
    recipe: PipelineRecipe,
) {
    AUTHORITY.with(|authority| {
        let mut authority = authority.borrow_mut();
        if !authority
            .context
            .as_ref()
            .is_some_and(|context| Rc::ptr_eq(context, gpu_context))
        {
            // Le contexte partagé de la plateforme, un compteur de plus.
            authority.context = Some(Rc::clone(gpu_context));
        }
        if let Some(context) = gpu_context.borrow().as_ref()
            && authority.machine.ready_generation() != Some(context.generation())
            && !authority.machine.recovering()
        {
            let identity = context.adapter_identity();
            // Noms copiés une fois par premier device, pour le rapport.
            authority.report.adapter = identity.name.clone();
            authority.report.original_adapter = identity.name.clone();
            authority
                .machine
                .first_device(context.generation(), identity);
            if context.device_lost() {
                // Perdu avant cette inscription : wgpu a déjà appelé son rappel, une seule fois,
                // quand l'automate ne connaissait pas cette génération. Signalé de nouveau,
                // pour le passage suivant.
                report_lost(context.generation());
            }
        }
        authority
            .renderers
            .retain(|renderer| renderer.strong_count() > 0);
        authority.renderers.push(Rc::downgrade(share));
        authority.atlases.retain(|atlas| atlas.strong_count() > 0);
        authority.atlases.push(Arc::downgrade(atlas));
    });
    let mut job = SHARED.job.lock();
    job.display = Some(display);
    job.recipe = Some(recipe);
}

/// Le device est perdu et son remplaçant n'est pas encore là.
pub(crate) fn recovering() -> bool {
    AUTHORITY.with(|authority| authority.borrow().machine.recovering())
}

/// Génération du device en service ; `None` pendant une récupération.
pub(crate) fn ready_generation() -> Option<u64> {
    AUTHORITY.with(|authority| authority.borrow().machine.ready_generation())
}

pub fn recovery_report() -> RecoveryReport {
    AUTHORITY.with(|authority| {
        let authority = authority.borrow();
        // Une copie du rapport par appel de la sonde, hors de toute frame.
        let mut report = authority.report.clone();
        report.generation = authority.machine.ready_generation();
        report.searching = authority.machine.search().is_some();
        report.renderers = authority
            .renderers
            .iter()
            .filter_map(RcWeak::upgrade)
            .map(|share| RendererReport {
                generation: share.generation.get(),
                has_resources: share
                    .state
                    .try_borrow()
                    .is_ok_and(|state| !matches!(*state, RendererState::Released)),
                presented: share.presented.get(),
            })
            .collect();
        report
    })
}

/// Fait avancer la récupération sur le fil de l'UI : pertes signalées, device créé. Appelé par
/// la plateforme à son réveil et par chaque renderer avant de dessiner ; une lecture atomique
/// quand rien n'attend.
pub fn pump_recovery() {
    pump();
}

pub(crate) fn pump() {
    if !SHARED.pending.swap(false, Ordering::AcqRel) {
        return;
    }
    let announces = AUTHORITY.with(|authority| match authority.try_borrow_mut() {
        Ok(mut authority) => authority.pump(),
        // Appel réentrant pendant un passage : celui en cours finit le travail.
        Err(_) => {
            SHARED.pending.store(true, Ordering::Release);
            Vec::new()
        }
    });
    for announce in announces {
        match announce {
            Announce::Lost(old) => {
                let slot = AnnouncedHold::fill(
                    old.map(|context| LostGpuHold::new(context.generation(), context)),
                );
                crate::external::lose_gpu();
                if let Some(hold) = slot.take() {
                    keep_while_release_pending(&hold);
                    hold_announced(hold);
                }
            }
            Announce::Ready(context) => context.publish(),
            Announce::Retire(context) => retire_gpu_objects(context),
            Announce::Search(search) => set_search(search),
        }
    }
}

impl Authority {
    fn pump(&mut self) -> Vec<Announce> {
        // Un tableau par passage utile (perte, device créé), jamais par frame.
        let mut announces = Vec::new();
        let lost = std::mem::take(&mut *SHARED.lost.lock());
        for generation in lost {
            // Une seule fois par génération : le rappel d'une autre génération est ignoré.
            let Some(search) = self.machine.device_lost(generation).cloned() else {
                continue;
            };
            self.report.losses += 1;
            let lost_at = Instant::now();
            self.lost_at = Some(lost_at);
            let old = self.release_consumers();
            // BUBBLE: le motif natif, tant que l'ancien device est tenu.
            LAST_LOSS.with(|last| {
                last.set(Some(DeviceLoss {
                    generation,
                    removed_reason: old.as_ref().and_then(removed_reason),
                }));
            });
            // La perte elle-même est déjà au journal, une fois, par le rappel de wgpu.
            log::info!(
                "GPU device {generation}: window resources released in {:.0} ms, recovering on \
                 the GpuRecovery thread",
                lost_at.elapsed().as_secs_f64() * 1000.0
            );
            announces.push(Announce::Lost(old));
            announces.push(Announce::Search(Some(search)));
        }
        if self.release_pending {
            self.release_renderers();
        }
        let created = SHARED.created.lock().take();
        if let Some(created) = created {
            let generation = created.context.generation();
            let identity = created.context.adapter_identity();
            // Perdu pendant le préchauffage de ses pipelines ou avant ce passage : son rappel
            // de perte est déjà passé, ignoré par l'automate (génération pas en service).
            let lost = created.context.device_lost();
            match self
                .machine
                .device_created(created.search, generation, &identity, lost)
            {
                // Lâché par le fil de récupération ; la recherche continue. Une ligne par
                // récupération.
                Created::Ignored if lost => {
                    self.report.stillborn += 1;
                    if !self.stillborn_reported {
                        self.stillborn_reported = true;
                        log::warn!(
                            "GPU device {generation} was lost before it came into service, \
                             searching again"
                        );
                    }
                    announces.push(Announce::Retire(created.context));
                }
                // Lâché par le fil de récupération : résultat d'une recherche abandonnée.
                Created::Ignored => {
                    self.report.abandoned += 1;
                    log::info!("GPU device {generation} arrived for an abandoned search, dropped");
                    announces.push(Announce::Retire(created.context));
                }
                verdict => {
                    if verdict == Created::Replace {
                        self.report.returns += 1;
                        log::info!(
                            "GPU {:?} is back: moving every window and the game to it",
                            identity.name
                        );
                        let old = self.release_consumers();
                        announces.push(Announce::Lost(old));
                    } else if let Some(lost_at) = self.lost_at.take() {
                        self.report.last_recovery_ms = Some(lost_at.elapsed().as_millis() as u64);
                    }
                    log::info!("GPU device {generation} in service on {:?}", identity.name);
                    self.stillborn_reported = false;
                    SHARED.job.lock().thread_failures = 0;
                    self.report.installed += 1;
                    self.report.adapter = identity.name;
                    if let Some(context) = &self.context {
                        // Le contexte des fenêtres : une poignée de plus sur les mêmes objets.
                        *context.borrow_mut() = Some(created.context.clone());
                    }
                    announces.push(Announce::Ready(created.context));
                }
            }
            // La recherche suivante (retour à la carte d'origine), ou plus aucune.
            announces.push(Announce::Search(self.machine.search().cloned()));
        }
        // Un fil de récupération fini par une panique repart tant qu'une recherche attend.
        ensure_thread();
        announces
    }

    /// Lâche l'ancien device partout où le fork le tient. Le jeu suit par son rappel. Rend le
    /// contexte des fenêtres, que [`pump`] tient pendant l'annonce au jeu ([`LostGpuHold`]).
    fn release_consumers(&mut self) -> Option<WgpuContext> {
        let old = self
            .context
            .as_ref()
            .and_then(|context| context.borrow_mut().take());
        self.atlases.retain(|atlas| match atlas.upgrade() {
            Some(atlas) => {
                atlas.release_device();
                true
            }
            None => false,
        });
        self.release_renderers();
        old
    }

    fn release_renderers(&mut self) {
        let ready = self.machine.ready_generation();
        let mut pending = false;
        self.renderers.retain(|renderer| {
            let Some(share) = renderer.upgrade() else {
                return false;
            };
            // Un renderer déjà refait pour le device en service garde ses ressources.
            if ready.is_some() && ready == Some(share.generation.get()) {
                return true;
            }
            match share.state.try_borrow_mut() {
                Ok(mut state) => {
                    *state = RendererState::Released;
                    share.generation.set(0);
                }
                Err(_) => pending = true,
            }
            true
        });
        self.release_pending = pending;
        if pending {
            SHARED.pending.store(true, Ordering::Release);
        } else {
            // Ressources de tous les renderers lâchées : la poignée peut partir.
            self.pending_hold = None;
        }
    }
}

/// Donne sa recherche au fil de récupération, et le lance s'il ne tourne pas.
fn set_search(search: Option<Search>) {
    SHARED.job.lock().search = search;
    SHARED.job_changed.notify_all();
    ensure_thread();
}

/// Lance le fil de récupération quand une recherche attend, ou qu'on lui confie un objet, et
/// qu'aucun fil ne tourne : à une nouvelle recherche, et après un fil fini par une panique ou
/// jamais lancé.
fn ensure_thread() {
    let spawn = {
        let mut job = SHARED.job.lock();
        let spawn = ((job.search.is_some() && job.display.is_some())
            || !job.retired.is_empty()
            || held_warning_at(&job).is_some())
            && !job.thread_alive
            && job.thread_failures <= MAX_THREAD_FAILURES;
        job.thread_alive |= spawn;
        spawn
    };
    if spawn
        && let Err(error) = std::thread::Builder::new()
            .name("GpuRecovery".to_owned())
            .spawn(recovery_thread)
    {
        log::error!("GPU recovery thread could not start: {error}");
        thread_failed();
    }
}

/// Le fil de récupération n'a pas démarré ou a paniqué : le passage suivant du fil de l'UI le
/// relance, [`MAX_THREAD_FAILURES`] fois au plus.
fn thread_failed() {
    let failures = {
        let mut job = SHARED.job.lock();
        job.thread_alive = false;
        job.thread_failures += 1;
        job.thread_failures
    };
    if failures > MAX_THREAD_FAILURES {
        log::error!("GPU recovery stopped after {failures} failures of its thread");
        return;
    }
    SHARED.pending.store(true, Ordering::Release);
    wake_ui();
}

/// Posé en tête du fil de récupération : une panique (un appel de wgpu qui refuse un device
/// mort, par exemple) laisserait `thread_alive` vrai, et plus aucune recherche ne partirait.
struct ThreadExit;

impl Drop for ThreadExit {
    fn drop(&mut self) {
        if std::thread::panicking() {
            log::error!("GPU recovery thread panicked");
            thread_failed();
        }
    }
}

fn current_search_is(job: &Job, id: u64) -> bool {
    job.search.as_ref().is_some_and(|search| search.id == id)
}

/// Lâche ce qui a été confié au fil, hors du verrou : détruire un device prend des dizaines de
/// millisecondes, et le fil de l'UI peut confier autre chose pendant ce temps.
fn drop_retired(job: &mut parking_lot::MutexGuard<'_, Job>) {
    while !job.retired.is_empty() {
        let retired = std::mem::take(&mut job.retired);
        parking_lot::MutexGuard::unlocked(job, || drop(retired));
    }
}

/// Le fil « GpuRecovery » : il essaie tant qu'une recherche est demandée, et s'arrête quand il
/// n'y en a plus. Tout ce qui est lent (énumération, création du device, destruction de
/// l'ancien) se passe ici.
fn recovery_thread() {
    let _exit = ThreadExit;
    // Recherche suivie : son numéro, son début, ses essais.
    let mut followed: Option<(u64, Instant, u32)> = None;
    let mut failure_reported = false;
    loop {
        let (search, display, recipe) = {
            let mut job = SHARED.job.lock();
            loop {
                drop_retired(&mut job);
                warn_if_held(&mut job);
                if let (Some(search), Some(display)) = (&job.search, &job.display) {
                    // Copies pour l'essai, une par tour : la recherche et un compteur.
                    break (search.clone(), Arc::clone(display), job.recipe);
                }
                // Sans recherche, le fil reste tant qu'une poignée gardée est à surveiller.
                let Some(warning_at) = held_warning_at(&job) else {
                    job.thread_alive = false;
                    return;
                };
                SHARED.job_changed.wait_until(&mut job, warning_at);
            }
        };
        let (since, attempt) = match &mut followed {
            Some((id, since, attempts)) if *id == search.id => {
                *attempts += 1;
                (*since, *attempts)
            }
            _ => {
                let since = Instant::now();
                followed = Some((search.id, since, 0));
                failure_reported = false;
                (since, 0)
            }
        };
        let delay = match search.purpose {
            Purpose::Recover => recovery_delay(attempt),
            Purpose::Return => return_delay(attempt),
        };
        {
            // Attente que réveille un changement de recherche. Ce qui est confié pendant
            // l'attente est lâché aussitôt, et toujours avant l'essai.
            let deadline = Instant::now() + delay;
            let mut job = SHARED.job.lock();
            loop {
                drop_retired(&mut job);
                warn_if_held(&mut job);
                // Un ancien device encore tenu par une poignée : pas d'essai avant qu'elle parte
                // (Direct3D 12 n'en rendrait pas), au plus jusqu'à son avertissement.
                let held_until = held_warning_at(&job);
                if !current_search_is(&job, search.id)
                    || (held_until.is_none() && Instant::now() >= deadline)
                {
                    break;
                }
                // L'avertissement d'une poignée est toujours à venir : `warn_if_held` vient de
                // passer.
                let wake = match held_until {
                    Some(at) if Instant::now() < deadline => at.min(deadline),
                    Some(at) => at,
                    None => deadline,
                };
                SHARED.job_changed.wait_until(&mut job, wake);
            }
            if !current_search_is(&job, search.id) {
                continue;
            }
        }
        match WgpuContext::recreate(display(), &search, since.elapsed()) {
            Ok(Some(context)) => {
                // BUBBLE: la sonde de perte du device voit chaque étape (rien hors d'elle).
                announce_to_probe(RecoveryProbeStage::Created, &context, &search);
                // Les pipelines d'une fenêtre se compilent ici, pas sur le fil de l'UI.
                if let Some(recipe) = recipe {
                    warm_pipelines(&context, recipe);
                }
                announce_to_probe(RecoveryProbeStage::Warmed, &context, &search);
                let mut job = SHARED.job.lock();
                if !current_search_is(&job, search.id) {
                    // Recherche abandonnée pendant l'essai : le device est lâché ici.
                    continue;
                }
                *SHARED.created.lock() = Some(CreatedDevice {
                    search: search.id,
                    context,
                });
                SHARED.pending.store(true, Ordering::Release);
                parking_lot::MutexGuard::unlocked(&mut job, wake_ui);
                // Le fil de l'UI prend le device, puis change la recherche (`set_search`, qui
                // réveille). S'il le refuse sans la changer, ce fil reprend ses essais.
                while current_search_is(&job, search.id) && SHARED.created.lock().is_some() {
                    SHARED.job_changed.wait(&mut job);
                    drop_retired(&mut job);
                }
            }
            // Aucune carte acceptable pour l'instant.
            Ok(None) => {}
            Err(error) => {
                if !failure_reported {
                    failure_reported = true;
                    log::warn!("GPU recovery attempt failed, retrying: {error:#}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};

    use super::{HOLD_WARNING, LostGpuHold, SHARED, hold_announced, retire_gpu_objects};

    /// Dit sur quel fil il a été lâché.
    struct DropWitness(mpsc::Sender<Option<String>>);

    impl Drop for DropWitness {
        fn drop(&mut self) {
            // Nom du fil copié pour le test.
            self.0
                .send(std::thread::current().name().map(str::to_owned))
                .ok();
        }
    }

    #[test]
    fn retired_objects_are_dropped_on_the_recovery_thread() {
        let (sender, receiver) = mpsc::channel();
        retire_gpu_objects(DropWitness(sender));
        let thread = receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("objet confié jamais lâché");
        assert_eq!(thread.as_deref(), Some("GpuRecovery"));
    }

    /// Un rappel du jeu qui garde la poignée de l'ancien device : une ligne au journal une
    /// fois le délai passé, une seule, et l'ancien device part au fil de récupération dès que la
    /// poignée est lâchée.
    #[test]
    fn a_kept_hold_is_reported_once_and_released_when_dropped() {
        /// Remet le délai du binaire de test, même si une assertion échoue.
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                SHARED.job.lock().hold_warning = HOLD_WARNING;
            }
        }
        let _restore = Restore;
        SHARED.job.lock().hold_warning = Duration::from_millis(100);
        let warnings = SHARED.job.lock().held_warnings;
        let (sender, receiver) = mpsc::channel();
        let hold = LostGpuHold::new(u64::MAX, DropWitness(sender));
        // Le rappel garde une poignée (compteur).
        let kept = hold.clone();
        hold_announced(hold);
        std::thread::sleep(Duration::from_millis(400));
        assert_eq!(SHARED.job.lock().held_warnings, warnings + 1);
        assert!(
            receiver.try_recv().is_err(),
            "ancien device lâché alors qu'une poignée le tient"
        );
        drop(kept);
        let thread = receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("ancien device jamais lâché après la poignée");
        assert_eq!(thread.as_deref(), Some("GpuRecovery"));
        assert_eq!(SHARED.job.lock().held_warnings, warnings + 1);
        assert!(
            !SHARED
                .job
                .lock()
                .held
                .iter()
                .any(|held| held.generation == u64::MAX)
        );
    }
}

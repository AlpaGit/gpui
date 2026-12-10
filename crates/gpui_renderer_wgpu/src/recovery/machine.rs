//! BUBBLE: l'automate de la récupération, sans wgpu : générations, recherches, choix de la
//! adapter. All recovery contract guarantees are specified and tested here:
//!
//! - une perte est signalée une seule fois par génération ;
//! - un rappel ou un résultat venu d'une autre génération ou d'une autre recherche est ignoré ;
//! - la carte d'origine est exigée un temps, puis une autre carte matérielle est acceptée, et
//!   la carte d'origine reprise dès qu'elle revient.

use std::time::Duration;

/// Ce qui désigne une carte graphique d'une énumération à l'autre. Deux cartes identiques ne
/// se distinguent pas : la première proposée est prise.
#[derive(Clone, Debug)]
pub(crate) struct AdapterIdentity {
    pub(crate) name: String,
    pub(crate) vendor: u32,
    pub(crate) device: u32,
    pub(crate) backend: wgpu::Backend,
}

/// Le nom ne compte pas : un pilote mis à jour peut le changer, et la carte ne serait plus
/// jamais reconnue comme celle d'origine.
impl PartialEq for AdapterIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.vendor == other.vendor && self.device == other.device && self.backend == other.backend
    }
}

impl Eq for AdapterIdentity {}

impl AdapterIdentity {
    pub(crate) fn of(info: &wgpu::AdapterInfo) -> Self {
        Self {
            // Copie du nom : une fois par device créé ou par carte énumérée, sur le fil de
            // récupération.
            name: info.name.clone(),
            vendor: info.vendor,
            device: info.device,
            backend: info.backend,
        }
    }
}

/// Une carte proposée par une énumération, dans l'ordre de préférence de `sort_adapters`.
pub(crate) struct Candidate {
    pub(crate) identity: AdapterIdentity,
    /// Rendu logiciel : jamais pris (la vraie carte peut revenir, comme l'amont).
    pub(crate) software: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Choice {
    /// La carte d'origine, à cet indice.
    Original(usize),
    /// Une autre carte matérielle, la carte d'origine ayant trop tardé.
    Other(usize),
    /// Rien d'acceptable pour l'instant.
    Wait,
}

/// Temps pendant lequel seule la carte d'origine est acceptée après une perte. Elle disparaît
/// de l'énumération tant qu'une référence à l'ancien device traîne (un travail de fond du jeu
/// qui finit), et le temps d'une réinstallation de pilote.
pub(crate) const ORIGINAL_ONLY: Duration = Duration::from_secs(10);

/// La carte à prendre : celle d'origine si elle est proposée, même en rendu logiciel (c'est
/// qu'il avait été accepté au départ) ; sinon, passé [`ORIGINAL_ONLY`] et seulement pour une
/// perte (`accept_other`), la première autre carte matérielle.
pub(crate) fn choose(
    original: &AdapterIdentity,
    candidates: &[Candidate],
    waited: Duration,
    accept_other: bool,
) -> Choice {
    if let Some(index) = candidates
        .iter()
        .position(|candidate| candidate.identity == *original)
    {
        return Choice::Original(index);
    }
    if !accept_other || waited < ORIGINAL_ONLY {
        return Choice::Wait;
    }
    candidates
        .iter()
        .position(|candidate| !candidate.software)
        .map_or(Choice::Wait, Choice::Other)
}

/// Attente avant l'essai numéro `attempt` (à partir de zéro) d'une recherche après une perte :
/// serrée au début, où la carte revient dès que le dernier consommateur a lâché l'ancien
/// device, puis d'une seconde.
pub(crate) fn recovery_delay(attempt: u32) -> Duration {
    match attempt {
        0 => Duration::from_millis(50),
        1..=8 => Duration::from_millis(250),
        _ => Duration::from_secs(1),
    }
}

/// Attente avant l'essai numéro `attempt` du retour vers la carte d'origine, le jeu tournant
/// sur une autre : 10 s, puis le double à chaque essai jusqu'à une minute.
pub(crate) fn return_delay(attempt: u32) -> Duration {
    let seconds = 10u64
        .checked_shl(attempt)
        .map_or(60, |seconds| seconds.min(60));
    Duration::from_secs(seconds)
}

/// Pourquoi le fil de récupération cherche un device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Purpose {
    /// Le device est perdu : plus rien ne se dessine tant qu'il n'y en a pas d'autre.
    Recover,
    /// Le jeu tourne sur une autre carte : seule la carte d'origine intéresse.
    Return,
}

/// Une recherche demandée au fil de récupération. Son numéro identifie ses résultats.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Search {
    pub(crate) id: u64,
    pub(crate) purpose: Purpose,
    pub(crate) original: AdapterIdentity,
}

#[derive(Debug, PartialEq, Eq)]
enum Phase {
    /// Avant le premier device (première fenêtre).
    Empty,
    /// Un device en service.
    Ready,
    /// Device perdu, consommateurs vidés, recherche en cours.
    Recovering,
}

/// Ce que le fil de l'UI fait d'un device créé par le fil de récupération.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Created {
    /// Résultat d'une recherche abandonnée : le device est lâché.
    Ignored,
    /// Le device entre en service ; les consommateurs étaient déjà vidés.
    Install,
    /// Retour à la carte d'origine : les consommateurs du device en service sont vidés, puis
    /// celui-ci entre en service.
    Replace,
}

pub(crate) struct Machine {
    phase: Phase,
    /// Génération du device en service, ou du dernier perdu.
    generation: u64,
    /// Carte du premier device : celle que la récupération exige, puis reprend.
    original: Option<AdapterIdentity>,
    /// Recherche en cours.
    search: Option<Search>,
    last_search: u64,
}

impl Machine {
    pub(crate) fn new() -> Self {
        Self {
            phase: Phase::Empty,
            generation: 0,
            original: None,
            search: None,
            last_search: 0,
        }
    }

    /// Génération du device en service ; `None` avant le premier et pendant une récupération.
    pub(crate) fn ready_generation(&self) -> Option<u64> {
        (self.phase == Phase::Ready).then_some(self.generation)
    }

    /// Le device est perdu et son remplaçant n'est pas encore en service.
    pub(crate) fn recovering(&self) -> bool {
        self.phase == Phase::Recovering
    }

    pub(crate) fn search(&self) -> Option<&Search> {
        self.search.as_ref()
    }

    /// Le premier device, créé avec la première fenêtre.
    pub(crate) fn first_device(&mut self, generation: u64, identity: AdapterIdentity) {
        self.phase = Phase::Ready;
        self.generation = generation;
        self.original = Some(identity);
        self.search = None;
    }

    fn start_search(&mut self, purpose: Purpose) -> Option<&Search> {
        // INVARIANT : une recherche ne part qu'après le premier device, qui pose `original`.
        let original = self.original.clone()?;
        self.last_search += 1;
        self.search = Some(Search {
            id: self.last_search,
            purpose,
            original,
        });
        self.search.as_ref()
    }

    /// Le rappel de perte du device de `generation`. Rend la recherche à lancer la première
    /// fois pour le device en service : c'est le moment de signaler la perte et de vider tous
    /// les consommateurs. Rend `None` pour une génération passée (rappel tardif de l'ancien
    /// device) ou déjà signalée.
    pub(crate) fn device_lost(&mut self, generation: u64) -> Option<&Search> {
        if self.phase != Phase::Ready || generation != self.generation {
            return None;
        }
        self.phase = Phase::Recovering;
        // Une recherche de retour en cours est abandonnée : son résultat sera ignoré.
        self.start_search(Purpose::Recover)
    }

    /// Un device créé par le fil de récupération pour la recherche `search`. `lost` : il a
    /// déjà signalé sa perte (pendant le préchauffage de ses pipelines, ou avant le passage du
    /// fil de l'UI). wgpu n'appelle son rappel qu'une fois, et [`Self::device_lost`] l'a
    /// ignoré, cette génération n'étant pas en service : le poser laisserait un device mort
    /// pour toujours. Il est refusé et la recherche continue.
    pub(crate) fn device_created(
        &mut self,
        search: u64,
        generation: u64,
        identity: &AdapterIdentity,
        lost: bool,
    ) -> Created {
        let Some(current) = &self.search else {
            return Created::Ignored;
        };
        if current.id != search || lost {
            return Created::Ignored;
        }
        let verdict = match (current.purpose, &self.phase) {
            (Purpose::Recover, Phase::Recovering) => Created::Install,
            (Purpose::Return, Phase::Ready) if *identity == current.original => Created::Replace,
            _ => return Created::Ignored,
        };
        let on_original = *identity == current.original;
        self.phase = Phase::Ready;
        self.generation = generation;
        self.search = None;
        if !on_original {
            self.start_search(Purpose::Return);
        }
        verdict
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(name: &str) -> AdapterIdentity {
        AdapterIdentity {
            name: name.to_owned(),
            vendor: 1,
            // Un identifiant par nom : l'identité d'une carte ne compare pas les noms.
            device: name.bytes().map(u32::from).sum(),
            backend: wgpu::Backend::Dx12,
        }
    }

    fn candidates(names: &[(&str, bool)]) -> Vec<Candidate> {
        names
            .iter()
            .map(|(name, software)| Candidate {
                identity: card(name),
                software: *software,
            })
            .collect()
    }

    /// La perte du device en service est signalée une fois ; un second rappel, ou celui d'un
    /// device d'une génération passée, ne signale rien.
    #[test]
    fn loss_is_signalled_once_per_generation() {
        let mut machine = Machine::new();
        assert_eq!(machine.device_lost(1), None);
        machine.first_device(1, card("dedicated"));
        assert_eq!(machine.ready_generation(), Some(1));

        let search = machine.device_lost(1).cloned();
        assert_eq!(
            search.as_ref().map(|search| search.purpose),
            Some(Purpose::Recover)
        );
        assert_eq!(machine.ready_generation(), None);
        assert_eq!(machine.device_lost(1), None);

        let id = search.map_or(0, |search| search.id);
        assert_eq!(
            machine.device_created(id, 2, &card("dedicated"), false),
            Created::Install
        );
        assert_eq!(machine.ready_generation(), Some(2));
        // Rappel tardif de l'ancien device.
        assert_eq!(machine.device_lost(1), None);
        assert_eq!(machine.ready_generation(), Some(2));
    }

    /// Le résultat d'une recherche abandonnée (une nouvelle perte est arrivée entre-temps) ou
    /// rendu deux fois est ignoré.
    #[test]
    fn late_results_are_ignored() {
        let mut machine = Machine::new();
        machine.first_device(1, card("dedicated"));
        let first = machine.device_lost(1).map_or(0, |search| search.id);
        assert_eq!(
            machine.device_created(first, 2, &card("dedicated"), false),
            Created::Install
        );
        assert_eq!(
            machine.device_created(first, 3, &card("dedicated"), false),
            Created::Ignored
        );
        let second = machine.device_lost(2).map_or(0, |search| search.id);
        assert_ne!(first, second);
        assert_eq!(
            machine.device_created(first, 4, &card("dedicated"), false),
            Created::Ignored
        );
        assert_eq!(machine.ready_generation(), None);
        assert_eq!(
            machine.device_created(second, 5, &card("dedicated"), false),
            Created::Install
        );
        assert_eq!(machine.ready_generation(), Some(5));
    }

    /// La carte d'origine est exigée pendant le délai ; ensuite une autre carte matérielle
    /// est prise, jamais le rendu logiciel.
    #[test]
    fn original_card_is_required_for_a_while() {
        let original = card("dedicated");
        let both = candidates(&[("dedicated", false), ("integrated", false)]);
        let without = candidates(&[("software", true), ("integrated", false)]);
        let software_only = candidates(&[("software", true)]);
        let long = ORIGINAL_ONLY + Duration::from_secs(1);

        assert_eq!(
            choose(&original, &both, Duration::ZERO, true),
            Choice::Original(0)
        );
        assert_eq!(
            choose(&original, &without, Duration::ZERO, true),
            Choice::Wait
        );
        assert_eq!(choose(&original, &without, long, true), Choice::Other(1));
        assert_eq!(choose(&original, &software_only, long, true), Choice::Wait);
        // Un premier device en rendu logiciel est repris tel quel.
        assert_eq!(
            choose(&card("software"), &software_only, Duration::ZERO, true),
            Choice::Original(0)
        );
        // Pour un retour, seule la carte d'origine compte.
        assert_eq!(choose(&original, &without, long, false), Choice::Wait);
        assert_eq!(choose(&original, &both, long, false), Choice::Original(0));
    }

    /// Sur une autre carte, une recherche de retour part aussitôt ; la carte d'origine
    /// retrouvée remplace le device en service. Une perte pendant cette recherche l'abandonne.
    #[test]
    fn game_returns_to_the_original_card() {
        let mut machine = Machine::new();
        machine.first_device(1, card("dedicated"));
        let recover = machine.device_lost(1).map_or(0, |search| search.id);
        assert_eq!(
            machine.device_created(recover, 2, &card("integrated"), false),
            Created::Install
        );
        let back = machine.search().cloned();
        assert_eq!(
            back.as_ref().map(|search| search.purpose),
            Some(Purpose::Return)
        );
        let back = back.map_or(0, |search| search.id);
        // Une autre carte ne fait pas un retour.
        assert_eq!(
            machine.device_created(back, 3, &card("integrated"), false),
            Created::Ignored
        );
        assert_eq!(
            machine.device_created(back, 3, &card("dedicated"), false),
            Created::Replace
        );
        assert_eq!(machine.ready_generation(), Some(3));
        assert_eq!(machine.search(), None);

        // Perte sur l'autre carte pendant la recherche de retour.
        let recover = machine.device_lost(3).map_or(0, |search| search.id);
        machine.device_created(recover, 4, &card("integrated"), false);
        let abandoned = machine.search().map_or(0, |search| search.id);
        let recover = machine.device_lost(4).map_or(0, |search| search.id);
        assert_eq!(
            machine.device_created(abandoned, 5, &card("dedicated"), false),
            Created::Ignored
        );
        assert_eq!(
            machine.device_created(recover, 6, &card("dedicated"), false),
            Created::Install
        );
        assert_eq!(machine.search(), None);
    }

    /// Les essais sont serrés au début d'une récupération, espacés ensuite ; ceux du retour
    /// vont de 10 s à une minute.
    /// Un device perdu avant d'être posé (pendant le préchauffage de ses pipelines) est
    /// refusé : la recherche reste la même, et le device suivant est posé.
    #[test]
    fn a_device_lost_before_it_is_installed_is_refused() {
        let mut machine = Machine::new();
        machine.first_device(1, card("dedicated"));
        let search = machine.device_lost(1).map_or(0, |search| search.id);

        // Le rappel de perte du device 2 arrive avant sa pose : ignoré, il n'est pas en service.
        assert_eq!(machine.device_lost(2), None);
        assert_eq!(
            machine.device_created(search, 2, &card("dedicated"), true),
            Created::Ignored
        );
        assert_eq!(machine.ready_generation(), None);
        assert_eq!(machine.search().map(|search| search.id), Some(search));

        assert_eq!(
            machine.device_created(search, 3, &card("dedicated"), false),
            Created::Install
        );
        assert_eq!(machine.ready_generation(), Some(3));
    }

    /// Un pilote mis à jour peut renommer la carte : elle reste la carte d'origine.
    #[test]
    fn a_renamed_card_is_still_the_original() {
        let original = card("dedicated");
        let renamed = AdapterIdentity {
            name: "dedicated, new driver".to_owned(),
            ..original
        };
        assert_eq!(original, renamed);
        assert_ne!(original, card("integrated"));
    }

    #[test]
    fn attempts_are_paced() {
        assert_eq!(recovery_delay(0), Duration::from_millis(50));
        assert_eq!(recovery_delay(3), Duration::from_millis(250));
        assert_eq!(recovery_delay(100), Duration::from_secs(1));
        assert_eq!(return_delay(0), Duration::from_secs(10));
        assert_eq!(return_delay(1), Duration::from_secs(20));
        assert_eq!(return_delay(2), Duration::from_secs(40));
        assert_eq!(return_delay(3), Duration::from_secs(60));
        assert_eq!(return_delay(200), Duration::from_secs(60));
    }
}

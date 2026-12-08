//! BUBBLE: santé de la surface d'une fenêtre, et ce qu'un incident lui fait faire.
//!
//! L'amont comptait toute erreur GPU du device partagé comme une frame ratée de chaque fenêtre,
//! et paniquait à dix de suite. Ici un incident de surface ne concerne que sa fenêtre : la
//! frame est sautée, la fenêtre se répare par paliers, puis espace ses essais. Elle peut rester
//! figée, le jeu continue, et rien ne touche au device des autres. La perte du device, qui
//! concerne tous ses consommateurs, ne passe pas par ici.

use std::fmt;
#[cfg(not(target_family = "wasm"))]
use std::time::{Duration, Instant};

/// Ce qui a empêché une frame d'être présentée.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SurfaceIncident {
    /// Image indisponible (délai dépassé, fenêtre occultée, surface absente) : la frame est
    /// sautée, il n'y a rien à réparer.
    Unavailable,
    /// Configuration périmée : la surface se reconfigure avant la frame suivante.
    Stale,
    /// Surface perdue alors que le device est vivant : elle se recrée pour cette fenêtre.
    Lost,
    /// Erreur de la frame : configuration refusée, acquisition, rendu.
    Failed(String),
}

impl fmt::Display for SurfaceIncident {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable => formatter.write_str("surface texture unavailable"),
            Self::Stale => formatter.write_str("surface configuration outdated"),
            Self::Lost => formatter.write_str("surface lost"),
            Self::Failed(error) => formatter.write_str(error),
        }
    }
}

/// Réparation d'un palier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Repair {
    /// Aucune : la frame suivante réessaie.
    None,
    /// Textures intermédiaires et atlas vidés, puis redessin complet.
    ResetCaches,
    /// Surface et pipelines de la fenêtre reconstruits sur le même device.
    Rebuild,
}

/// Ce que la fenêtre fait d'un incident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Response {
    pub(crate) repair: Repair,
    /// La surface se recrée (perdue, ou reconstruite avec les pipelines).
    pub(crate) recreate_surface: bool,
    /// Le journal en garde une ligne : premier incident d'une série, ou nouveau palier.
    pub(crate) report: bool,
    /// Incidents de suite, celui-ci compris.
    pub(crate) streak: u32,
    /// Attente avant le prochain essai, en secondes ; zéro : à la frame suivante.
    pub(crate) pause_seconds: u32,
}

/// L'instant d'un incident. Le navigateur n'a pas l'horloge de `std` : les essais n'y sont pas
/// espacés (ses frames viennent de `requestAnimationFrame`), seuls les paliers comptent.
#[cfg(not(target_family = "wasm"))]
pub(crate) type Moment = Instant;
#[cfg(target_family = "wasm")]
pub(crate) type Moment = ();

pub(crate) fn now() -> Moment {
    #[cfg(not(target_family = "wasm"))]
    {
        Instant::now()
    }
}

pub(crate) struct SurfaceHealth {
    /// La configuration demandée n'est pas encore celle de la surface.
    stale: bool,
    /// Incidents de suite depuis la dernière frame présentée, images indisponibles exclues.
    streak: u32,
    /// Une frame sautée attend d'être présentée de nouveau.
    retry: bool,
    /// Attente du dernier palier, pour n'écrire au journal que ses changements.
    pause_seconds: u32,
    #[cfg(not(target_family = "wasm"))]
    retry_at: Option<Instant>,
}

impl SurfaceHealth {
    /// Au troisième incident de suite, les caches sont vidés (l'amont le faisait au sixième).
    const RESET_AT: u32 = 3;
    /// Au sixième, la surface et les pipelines sont reconstruits.
    const REBUILD_AT: u32 = 6;
    /// Au-delà, l'attente double à chaque essai, de une seconde à ce plafond.
    const LONGEST_PAUSE_SECONDS: u32 = 30;

    pub(crate) fn new(stale: bool) -> Self {
        Self {
            stale,
            streak: 0,
            retry: false,
            pause_seconds: 0,
            #[cfg(not(target_family = "wasm"))]
            retry_at: None,
        }
    }

    pub(crate) fn is_stale(&self) -> bool {
        self.stale
    }

    pub(crate) fn mark_stale(&mut self) {
        self.stale = true;
    }

    /// La surface vient d'accepter la configuration demandée.
    pub(crate) fn configured(&mut self) {
        self.stale = false;
    }

    /// Une attente court encore : pas de frame. `now` n'est lu que si une attente est posée.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn paused(&self, now: impl FnOnce() -> Moment) -> bool {
        self.retry_at.is_some_and(|retry_at| now() < retry_at)
    }

    #[cfg(target_family = "wasm")]
    pub(crate) fn paused(&self, _now: impl FnOnce() -> Moment) -> bool {
        false
    }

    /// Une frame sautée est à présenter de nouveau, et son attente est passée.
    pub(crate) fn present_due(&self, now: impl FnOnce() -> Moment) -> bool {
        self.retry && !self.paused(now)
    }

    /// Une frame est présentée. Rend la longueur de la série d'incidents qu'elle termine, quand
    /// celle-ci avait atteint un palier (le journal a alors dit que la fenêtre se réparait).
    pub(crate) fn presented(&mut self) -> Option<u32> {
        let streak = std::mem::take(&mut self.streak);
        self.retry = false;
        self.pause_seconds = 0;
        #[cfg(not(target_family = "wasm"))]
        {
            self.retry_at = None;
        }
        (streak >= Self::RESET_AT).then_some(streak)
    }

    pub(crate) fn record(&mut self, incident: &SurfaceIncident, now: Moment) -> Response {
        if *incident == SurfaceIncident::Unavailable {
            return Response {
                repair: Repair::None,
                recreate_surface: false,
                report: false,
                streak: self.streak,
                pause_seconds: 0,
            };
        }
        self.streak = self.streak.saturating_add(1);
        self.retry = true;
        if matches!(incident, SurfaceIncident::Stale | SurfaceIncident::Lost) {
            self.stale = true;
        }
        let repair = match self.streak {
            Self::RESET_AT => Repair::ResetCaches,
            Self::REBUILD_AT => Repair::Rebuild,
            _ => Repair::None,
        };
        let pause_seconds = match self.streak.checked_sub(Self::REBUILD_AT + 1) {
            // 1, 2, 4, 8, 16, puis le plafond.
            Some(doublings) => 1u32
                .checked_shl(doublings)
                .map_or(Self::LONGEST_PAUSE_SECONDS, |seconds| {
                    seconds.min(Self::LONGEST_PAUSE_SECONDS)
                }),
            None => 0,
        };
        let new_pause = pause_seconds != self.pause_seconds;
        self.pause_seconds = pause_seconds;
        #[cfg(not(target_family = "wasm"))]
        {
            self.retry_at =
                (pause_seconds > 0).then(|| now + Duration::from_secs(u64::from(pause_seconds)));
        }
        #[cfg(target_family = "wasm")]
        let () = now;
        // Une configuration périmée est courante (redimensionnement sous Linux) : elle ne
        // s'écrit que si elle se répète jusqu'à un palier.
        let first = self.streak == 1 && *incident != SurfaceIncident::Stale;
        Response {
            repair,
            recreate_surface: *incident == SurfaceIncident::Lost || repair == Repair::Rebuild,
            report: first || repair != Repair::None || new_pause,
            streak: self.streak,
            pause_seconds,
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    fn failed() -> SurfaceIncident {
        SurfaceIncident::Failed("validation".to_owned())
    }

    /// Une image indisponible ne compte pas et ne demande rien.
    #[test]
    fn unavailable_texture_is_only_a_skipped_frame() {
        let mut health = SurfaceHealth::new(false);
        let response = health.record(&SurfaceIncident::Unavailable, Instant::now());
        assert_eq!(response.repair, Repair::None);
        assert!(!response.recreate_surface && !response.report);
        assert!(!health.is_stale());
        assert!(!health.present_due(Instant::now));
    }

    /// Configuration périmée : reconfiguration et nouvelle présentation, sans bruit ; surface
    /// perdue : recréée, et dite au journal.
    #[test]
    fn stale_and_lost_surfaces_repair_this_window_only() {
        let mut health = SurfaceHealth::new(false);
        let stale = health.record(&SurfaceIncident::Stale, Instant::now());
        assert!(health.is_stale() && health.present_due(Instant::now));
        assert!(!stale.recreate_surface && !stale.report);
        health.configured();
        assert_eq!(health.presented(), None);

        let lost = health.record(&SurfaceIncident::Lost, Instant::now());
        assert!(lost.recreate_surface && lost.report && health.is_stale());
    }

    /// L'échelle : caches vidés au troisième échec, reconstruction au sixième, puis des essais
    /// espacés de 1 à 30 s. Aucun nombre d'échecs ne fait autre chose (l'amont paniquait à dix),
    /// et le journal n'écrit que les paliers.
    #[test]
    fn repeated_failures_climb_a_bounded_ladder() {
        let mut health = SurfaceHealth::new(false);
        let start = Instant::now();
        let mut repairs = Vec::new();
        let mut pauses = Vec::new();
        let mut reports = 0;
        for attempt in 1..=1000u32 {
            let response = health.record(&failed(), start);
            assert_eq!(response.streak, attempt);
            repairs.push(response.repair);
            pauses.push(response.pause_seconds);
            reports += u32::from(response.report);
        }
        assert_eq!(repairs[2], Repair::ResetCaches);
        assert_eq!(repairs[5], Repair::Rebuild);
        assert_eq!(
            repairs
                .iter()
                .filter(|repair| **repair != Repair::None)
                .count(),
            2
        );
        assert_eq!(pauses[..12], [0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16, 30]);
        assert!(pauses[12..].iter().all(|pause| *pause == 30));
        // Premier échec, deux réparations, six attentes différentes.
        assert_eq!(reports, 9);

        // Pendant l'attente, pas de frame ; ensuite l'essai reprend.
        assert!(health.paused(|| start + Duration::from_secs(29)));
        assert!(!health.present_due(|| start + Duration::from_secs(29)));
        assert!(health.present_due(|| start + Duration::from_secs(30)));
        // Une frame présentée remet tout à zéro.
        assert_eq!(health.presented(), Some(1000));
        assert!(!health.paused(|| start));
        assert_eq!(health.record(&failed(), start).streak, 1);
    }
}

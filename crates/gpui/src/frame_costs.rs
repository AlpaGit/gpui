//! BUBBLE: coûts cumulés des images du processus, lus par le relevé de scène du jeu
//! (`Ctrl+Maj+F12`) : dessin GPUI d'une fenêtre (mise en page et peinture), puis pour chaque
//! présentation l'attente de l'image d'écran, l'encodage de l'interface et la présentation, et le
//! temps GPU mesuré par requêtes d'horodatage (carte du jeu et interface).
//!
//! Compteurs atomiques relâchés, globaux au processus : le jeu n'a qu'une fenêtre, et ces chiffres
//! doivent traverser GPUI, son moteur de rendu et l'application sans changer leurs signatures.
//! Aucun verrou ni allocation sur le chemin de l'image. Les maxima repartent de zéro à chaque
//! lecture ([`take`]) : un seul lecteur, le relevé, une fois par seconde.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// Travail GPU horodaté.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuWork {
    /// La carte du jeu, rendue dans sa texture.
    Map,
    /// L'interface GPUI, composée dans l'image d'écran (carte comprise).
    Interface,
}

/// Demandeur d'une présentation sans redessin de la fenêtre (`Window::request_present` ou
/// `request_present_relaxed`), compté pour le relevé.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentSource {
    /// La carte du jeu, à chaque image rendue dans son rappel.
    Map,
    /// Un aperçu de personnage animé (portrait, fenêtres).
    Preview,
    /// Une image animée d'un texte (émote du chat).
    InlinePictures,
    /// La minimap ou la carte du monde.
    Minimap,
}

/// Nombre de [`PresentSource`].
pub const PRESENT_SOURCES: usize = 4;

struct Counter {
    count: AtomicU64,
    total_ns: AtomicU64,
    max_ns: AtomicU64,
}

impl Counter {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            total_ns: AtomicU64::new(0),
            max_ns: AtomicU64::new(0),
        }
    }

    fn add(&self, ns: u64) {
        self.count.fetch_add(1, Relaxed);
        self.total_ns.fetch_add(ns, Relaxed);
        self.max_ns.fetch_max(ns, Relaxed);
    }

    fn take(&self) -> Spent {
        Spent {
            count: self.count.load(Relaxed),
            total_ns: self.total_ns.load(Relaxed),
            max_ns: self.max_ns.swap(0, Relaxed),
        }
    }
}

static DRAW: Counter = Counter::new();
static ACQUIRE: Counter = Counter::new();
static ENCODE: Counter = Counter::new();
static PRESENT: Counter = Counter::new();
static GPU_MAP: Counter = Counter::new();
static GPU_INTERFACE: Counter = Counter::new();
static PRESENT_REQUESTS: [AtomicU64; PRESENT_SOURCES] =
    [const { AtomicU64::new(0) }; PRESENT_SOURCES];
static RELAXED_ALONE: AtomicU64 = AtomicU64::new(0);

/// Un compteur à un instant : nombre et durée totale depuis le lancement, maximum depuis la
/// lecture précédente. `Copy` : trois entiers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spent {
    /// Occurrences depuis le lancement.
    pub count: u64,
    /// Durée cumulée depuis le lancement, en nanosecondes.
    pub total_ns: u64,
    /// Plus longue occurrence depuis la lecture précédente, en nanosecondes.
    pub max_ns: u64,
}

/// Tous les compteurs à un instant. `Copy` : des entiers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameCosts {
    /// Dessin d'une fenêtre : préparation, mise en page et peinture des vues.
    pub draw: Spent,
    /// Attente de l'image d'écran (`get_current_texture`).
    pub acquire: Spent,
    /// Encodage et soumission de la scène GPUI.
    pub encode: Spent,
    /// Présentation de l'image d'écran.
    pub present: Spent,
    /// Temps GPU horodaté de la carte du jeu.
    pub gpu_map: Spent,
    /// Temps GPU horodaté de l'interface.
    pub gpu_interface: Spent,
    /// Demandes de présentation depuis le lancement, par [`PresentSource`].
    pub present_requests: [u64; PRESENT_SOURCES],
    /// Présentations parties seules faute d'autre image dans l'attente permise
    /// (`Window::request_present_relaxed`), depuis le lancement.
    pub relaxed_alone: u64,
}

fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// Un dessin de fenêtre.
pub fn record_draw(spent: Duration) {
    DRAW.add(nanos(spent));
}

/// Une présentation : attente de l'image d'écran, encodage, présentation.
pub fn record_present(acquire: Duration, encode: Duration, present: Duration) {
    ACQUIRE.add(nanos(acquire));
    ENCODE.add(nanos(encode));
    PRESENT.add(nanos(present));
}

/// Un intervalle GPU mesuré.
pub fn record_gpu(work: GpuWork, nanoseconds: u64) {
    match work {
        GpuWork::Map => GPU_MAP.add(nanoseconds),
        GpuWork::Interface => GPU_INTERFACE.add(nanoseconds),
    }
}

/// Une demande de présentation de `source`.
pub fn record_present_request(source: PresentSource) {
    PRESENT_REQUESTS[source as usize].fetch_add(1, Relaxed);
}

/// Une présentation partie seule, après l'attente permise.
pub fn record_relaxed_alone() {
    RELAXED_ALONE.fetch_add(1, Relaxed);
}

/// Les compteurs maintenant ; remet les maxima à zéro.
pub fn take() -> FrameCosts {
    FrameCosts {
        draw: DRAW.take(),
        acquire: ACQUIRE.take(),
        encode: ENCODE.take(),
        present: PRESENT.take(),
        gpu_map: GPU_MAP.take(),
        gpu_interface: GPU_INTERFACE.take(),
        present_requests: std::array::from_fn(|index| PRESENT_REQUESTS[index].load(Relaxed)),
        relaxed_alone: RELAXED_ALONE.load(Relaxed),
    }
}

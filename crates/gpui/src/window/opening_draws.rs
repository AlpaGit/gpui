//! Compte les vrais dessins d'une fenêtre pendant une ouverture d'interface.

use std::{
    cell::RefCell,
    rc::{Rc, Weak},
    time::Duration,
};

use super::{Instant, Window};
use crate::EntityId;

/// Observe les dessins jusqu'à ce que ce témoin soit lâché, sans en demander.
pub struct OpeningDraws(Rc<RefCell<Sample>>);

#[derive(Default)]
struct Sample {
    summary: OpeningDrawSummary,
    last: Option<Instant>,
    scene: Option<EntityId>,
}

/// Dessins de la fenêtre et rasters synchrones de la scène observée.
#[derive(Default)]
pub struct OpeningDrawSummary {
    /// Nombre de vrais dessins de la fenêtre GPUI.
    pub count: u32,
    /// Plus grand intervalle entre deux débuts de dessin.
    pub gap: Duration,
    /// Somme du temps de raster et de conversion sur le fil de l'interface.
    pub raster: Duration,
    /// Rendu synchrone le plus long de la scène.
    pub heaviest: Option<OpeningRasterPeak>,
}

/// Dimensions et coût du rendu synchrone le plus long.
pub struct OpeningRasterPeak {
    /// Nom du nœud peint.
    pub node: Box<str>,
    /// Dimensions effectives du raster produit, en pixels physiques.
    pub size: [u32; 2],
    /// Temps de raster et de conversion.
    pub duration: Duration,
}

impl OpeningDraws {
    /// Associe le relevé des rasters à la scène qui vient d'être montée.
    pub fn track_scene(&self, scene: EntityId) {
        self.0.borrow_mut().scene = Some(scene);
    }

    /// Prend les mesures de ce témoin.
    pub fn finish(&self) -> OpeningDrawSummary {
        std::mem::take(&mut self.0.borrow_mut().summary)
    }
}

#[derive(Default)]
pub(super) struct OpeningDrawWatches(Vec<Weak<RefCell<Sample>>>);

impl OpeningDrawWatches {
    pub(super) fn record(&mut self) {
        if self.0.is_empty() {
            return;
        }
        let now = Instant::now();
        self.0.retain(|weak| {
            let Some(watch) = weak.upgrade() else {
                return false;
            };
            let mut sample = watch.borrow_mut();
            sample.summary.count += 1;
            if let Some(last) = sample.last.replace(now) {
                sample.summary.gap = sample.summary.gap.max(now.saturating_duration_since(last));
            }
            true
        });
    }
}

impl Window {
    /// Relève passivement les dessins de cette fenêtre pendant la vie du témoin.
    pub fn track_opening_draws(&mut self) -> OpeningDraws {
        let watch = Rc::new(RefCell::new(Sample::default()));
        self.opening_draws.0.push(Rc::downgrade(&watch));
        OpeningDraws(watch)
    }

    /// Une ouverture relève éventuellement des rasters à ce dessin.
    pub fn tracks_opening_rasters(&self) -> bool {
        !self.opening_draws.0.is_empty()
    }

    /// Ajoute un raster du fil de l'interface au relevé de sa scène.
    pub fn record_opening_raster(
        &self,
        scene: EntityId,
        node: &str,
        size: [u32; 2],
        duration: Duration,
    ) {
        for watch in self.opening_draws.0.iter().filter_map(Weak::upgrade) {
            let mut sample = watch.borrow_mut();
            if sample.scene != Some(scene) {
                continue;
            }
            let summary = &mut sample.summary;
            summary.raster += duration;
            if summary
                .heaviest
                .as_ref()
                .is_none_or(|peak| duration > peak.duration)
            {
                summary.heaviest = Some(OpeningRasterPeak {
                    node: node.into(),
                    size,
                    duration,
                });
            }
        }
    }
}

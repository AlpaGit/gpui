//! BUBBLE: temps GPU d'un travail encodé (carte du jeu, interface), par requêtes d'horodatage au
//! début et à la fin de son encodeur, relu de façon asynchrone et versé dans
//! [`gpui::frame_costs`]. Aucune attente du GPU : une lecture pas encore prête est reprise à
//! l'image suivante, et une image n'est horodatée que si une case est libre.

use std::cell::Cell;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

use gpui::frame_costs::{self, GpuWork};

/// Cases en vol : une lecture rend sa case deux ou trois images plus tard.
const SLOTS: usize = 3;
/// Une image horodatée sur `SAMPLE_EVERY` : la lecture asynchrone confie un rappel au tas de
/// wgpu, qu'on ne paie ainsi que 15 fois par seconde à 60 images par seconde.
const SAMPLE_EVERY: u32 = 4;
/// Deux horodatages de 8 octets par case.
const SLOT_BYTES: u64 = 16;
// BUBBLE: seule la zone de résolution impose un alignement par case. La copie
// vers le tampon de lecture part de cet offset et ne prend que les deux horodatages.
const RESOLVE_BYTES: u64 = resolve_offset(SLOTS - 1) + SLOT_BYTES;

const fn resolve_offset(slot: usize) -> u64 {
    wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT * slot as u64
}

fn decode_timestamps(bytes: &[u8]) -> Option<(u64, u64)> {
    let (start, rest) = bytes.split_first_chunk()?;
    let end = rest.first_chunk()?;
    Some((u64::from_le_bytes(*start), u64::from_le_bytes(*end)))
}

const FREE: u8 = 0;
const PENDING: u8 = 1;
const MAPPED: u8 = 2;
const FAILED: u8 = 3;

/// Horloge GPU d'un travail. Les tampons et les états sont créés une fois, à la création.
pub struct GpuClock {
    work: GpuWork,
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: [wgpu::Buffer; SLOTS],
    /// Partagés avec le rappel de lecture de wgpu, qui peut tourner sur un autre fil.
    states: [Arc<AtomicU8>; SLOTS],
    period_ns: f64,
    /// Images vues depuis la création, pour n'en horodater qu'une sur [`SAMPLE_EVERY`].
    frame: Cell<u32>,
}

/// Case horodatée dans l'encodeur en cours, à fermer par [`GpuClock::end`] puis
/// [`GpuClock::submitted`]. `Copy` : un indice.
#[derive(Clone, Copy, Debug)]
pub struct GpuSpan(usize);

/// Ce que l'horloge demande au device, pris seulement si l'adaptateur l'a (`wgpu_context.rs`).
pub(crate) const FEATURES: wgpu::Features =
    wgpu::Features::TIMESTAMP_QUERY.union(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

impl GpuClock {
    /// Aucune horloge si le device n'horodate pas dans un encodeur.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, work: GpuWork) -> Option<Self> {
        if !device.features().contains(FEATURES) {
            return None;
        }
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("horloge GPU"),
            ty: wgpu::QueryType::Timestamp,
            count: (SLOTS * 2) as u32,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("horloge GPU : résolution"),
            size: RESOLVE_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("horloge GPU : lecture"),
                size: SLOT_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Some(Self {
            work,
            queries,
            resolve,
            readback,
            states: std::array::from_fn(|_| Arc::new(AtomicU8::new(FREE))),
            period_ns: f64::from(queue.get_timestamp_period()),
            frame: Cell::new(0),
        })
    }

    /// Verse les lectures arrivées, puis horodate le début de `encoder` si c'est son tour et
    /// qu'une case est libre.
    pub fn begin(&self, encoder: &mut wgpu::CommandEncoder) -> Option<GpuSpan> {
        self.collect();
        let frame = self.frame.get().wrapping_add(1);
        self.frame.set(frame);
        if !frame.is_multiple_of(SAMPLE_EVERY) {
            return None;
        }
        let slot = self
            .states
            .iter()
            .position(|state| state.load(Ordering::Acquire) == FREE)?;
        encoder.write_timestamp(&self.queries, (slot * 2) as u32);
        Some(GpuSpan(slot))
    }

    /// Horodate la fin de `encoder` et prépare la copie de la case vers son tampon de lecture.
    pub fn end(&self, encoder: &mut wgpu::CommandEncoder, GpuSpan(slot): GpuSpan) {
        let first = (slot * 2) as u32;
        encoder.write_timestamp(&self.queries, first + 1);
        let offset = resolve_offset(slot);
        encoder.resolve_query_set(&self.queries, first..first + 2, &self.resolve, offset);
        encoder.copy_buffer_to_buffer(&self.resolve, offset, &self.readback[slot], 0, SLOT_BYTES);
    }

    /// Après la soumission de l'encodeur : demande la lecture de la case.
    pub fn submitted(&self, GpuSpan(slot): GpuSpan) {
        let state = Arc::clone(&self.states[slot]);
        state.store(PENDING, Ordering::Release);
        self.readback[slot]
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                state.store(
                    if result.is_ok() { MAPPED } else { FAILED },
                    Ordering::Release,
                );
            });
    }

    fn collect(&self) {
        for (state, buffer) in self.states.iter().zip(&self.readback) {
            match state.load(Ordering::Acquire) {
                MAPPED => {
                    let span = buffer
                        .slice(..)
                        .get_mapped_range()
                        .ok()
                        .and_then(|bytes| decode_timestamps(&bytes));
                    buffer.unmap();
                    if let Some((start, end)) = span
                        && end > start
                    {
                        let nanoseconds = ((end - start) as f64 * self.period_ns) as u64;
                        frame_costs::record_gpu(self.work, nanoseconds);
                    }
                    state.store(FREE, Ordering::Release);
                }
                FAILED => state.store(FREE, Ordering::Release),
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_slot_resolves_and_reads_back_its_own_timestamps() {
        let mut resolve = [0u8; RESOLVE_BYTES as usize];
        let mut previous_end = 0;
        let timestamps: [(u64, u64); SLOTS] = [
            (0x0102_0304_0506_0708, 0x1112_1314_1516_1718),
            (0x2122_2324_2526_2728, 0x3132_3334_3536_3738),
            (0x4142_4344_4546_4748, 0x5152_5354_5556_5758),
        ];

        for (slot, (start, end)) in timestamps.into_iter().enumerate() {
            let offset = resolve_offset(slot);
            let range_end = offset + SLOT_BYTES;
            assert_eq!(
                offset % wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
                0,
                "case {slot}"
            );
            assert_eq!(offset % wgpu::COPY_BUFFER_ALIGNMENT, 0);
            assert!(offset >= previous_end);
            assert!(range_end <= RESOLVE_BYTES);

            let resolved = &mut resolve[offset as usize..range_end as usize];
            resolved[..8].copy_from_slice(&start.to_le_bytes());
            resolved[8..].copy_from_slice(&end.to_le_bytes());
            previous_end = range_end;
        }

        let mut readback = [0u8; SLOT_BYTES as usize];
        assert_eq!(SLOT_BYTES % wgpu::COPY_BUFFER_ALIGNMENT, 0);
        for (slot, expected) in timestamps.into_iter().enumerate() {
            let offset = resolve_offset(slot) as usize;
            readback.copy_from_slice(&resolve[offset..offset + SLOT_BYTES as usize]);
            assert_eq!(decode_timestamps(&readback), Some(expected), "case {slot}");
        }
    }
}

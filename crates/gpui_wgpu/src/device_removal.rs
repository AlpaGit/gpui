//! BUBBLE: provoque une vraie perte du device Direct3D 12, pour la sonde de perte du device de
//! host GPU loss test probe (`--gpu-loss-probe`).
//!
//! Ce module n'a qu'un appelant : la sonde, derrière son option de ligne de commande. Ni GPUI
//! ni aucun autre chemin du jeu ne l'appelle, et il n'exporte rien d'autre que ce qu'il faut à
//! la sonde. Ne pas lui donner d'autre appelant.

use anyhow::{Context as _, Result};
use windows::{Win32::Graphics::Direct3D12::ID3D12Device5, core::Interface as _};

use crate::ExternalGpu;

/// Marque le device de `gpu` comme retiré (`ID3D12Device5::RemoveDevice`) : c'est la perte que
/// voit le jeu quand le pilote se réinstalle ou plante. Elle est locale à ce processus : ni
/// l'écran ni les autres applications ne sont touchés. wgpu la découvre à son appel suivant
/// (soumission, présentation) et appelle alors son rappel de perte.
///
/// Pour la sonde de perte du device seulement : voir la tête du module.
pub fn remove_device_for_loss_probe(gpu: &ExternalGpu) -> Result<()> {
    // SAFETY: lecture du device Direct3D 12 que wgpu garde vivant derrière `gpu.device` ; la
    // poignée rendue ne sort pas de cette fonction.
    let device = unsafe { gpu.device.as_hal::<wgpu::hal::api::Dx12>() }
        .context("le device n'est pas un device Direct3D 12")?;
    let device: ID3D12Device5 = device
        .raw_device()
        .cast()
        .context("ID3D12Device5 absent (Windows 10 d'avant la version 1809)")?;
    // SAFETY: appel COM sans argument sur une interface valide.
    unsafe { device.RemoveDevice() };
    Ok(())
}

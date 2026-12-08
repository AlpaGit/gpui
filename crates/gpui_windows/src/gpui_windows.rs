// BUBBLE: modules du moteur Direct3D 11 retirés (`directx_*`), rendu par gpui_wgpu.
#![cfg(target_os = "windows")]

mod clipboard;
mod destination_list;
mod dialog;
mod direct_manipulation;
// Text uses cosmic-text; `DirectWriteTextSystem` remains available for
// suivre l'amont, inutilisé, et seuls les réglages de rendu du système en servent encore.
#[allow(dead_code)]
mod direct_write;
mod dispatcher;
mod display;
mod events;
// BUBBLE: limite des paniques Rust aux deux points d'entrée Win32 de GPUI.
mod fatal_panic;
mod image_cursor;
mod keyboard;
mod platform;
// BUBBLE: séparation déplacement pur / redimensionnement dans la boucle modale Win32.
mod size_move;
mod system_notifications;
mod system_settings;
mod util;
// BUBBLE: curseurs Chromium sans équivalent système Windows.
mod cursor_resource;
mod vsync;
mod window;
mod wrapper;

pub(crate) use clipboard::*;
pub(crate) use destination_list::*;
pub(crate) use direct_write::*;
pub(crate) use dispatcher::*;
pub(crate) use display::*;
pub(crate) use events::*;
pub(crate) use keyboard::*;
pub(crate) use platform::*;
pub(crate) use size_move::*;
pub(crate) use system_notifications::*;
pub(crate) use system_settings::*;
pub(crate) use util::*;
pub(crate) use vsync::*;
pub(crate) use window::*;
pub(crate) use wrapper::*;

pub use fatal_panic::set_fatal_panic_handler;
pub use platform::WindowsPlatform;

pub(crate) use windows::Win32::Foundation::HWND;

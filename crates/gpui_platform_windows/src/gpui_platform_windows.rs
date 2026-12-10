#![cfg(target_os = "windows")]

mod clipboard;
mod destination_list;
mod dialog;
mod direct_manipulation;
// With wgpu, text uses cosmic-text and only the system's text settings are read here.
#[cfg_attr(feature = "wgpu", allow(dead_code))]
mod direct_write;
mod dispatcher;
mod display;
mod events;
mod graphics;
// BUBBLE: Rust panics stop at GPUI's two Win32 entry points.
mod fatal_panic;
// BUBBLE: application cursor images.
mod image_cursor;
mod keyboard;
mod platform;
// BUBBLE: a pure move apart from a resize in the Win32 modal loop.
mod size_move;
mod system_notifications;
mod system_settings;
mod util;
// BUBBLE: Chromium cursors without a Windows system equivalent.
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

// `cfg(test)` here doesn't build `gpui_renderer_d3d11`'s headless renderer; only its features do.
#[cfg(all(
    feature = "d3d11",
    any(feature = "test-support", feature = "bench-support")
))]
pub use gpui_renderer_d3d11::D3D11HeadlessRenderer;

pub(crate) use windows::Win32::Foundation::HWND;

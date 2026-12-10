//! BUBBLE: Windows handles for application cursor images.

use std::collections::HashMap;

use gpui::{CursorImage, CursorImageKey};
use gpui_util::ResultExt;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateIconFromResourceEx, DestroyCursor, HCURSOR, LR_DEFAULTCOLOR,
};

/// Handles stay alive for the life of the platform, including while messages reference them.
#[derive(Default)]
pub(crate) struct CursorImages(HashMap<(CursorImageKey, [i32; 2]), Option<OwnedCursor>>);

impl CursorImages {
    pub(crate) fn get(&mut self, image: CursorImage, scale: f32) -> Option<HCURSOR> {
        let size = image
            .size()
            .map(|side| (f32::from(side) * scale).round().clamp(1., 4096.) as i32);
        self.0
            .entry((image.key(), size))
            .or_insert_with(|| load(&image, size))
            .as_ref()
            .map(|cursor| cursor.0)
    }
}

struct OwnedCursor(HCURSOR);

impl Drop for OwnedCursor {
    fn drop(&mut self) {
        // SAFETY: this is the owned handle returned by CreateIconFromResourceEx without LR_SHARED.
        unsafe { DestroyCursor(self.0) }.log_err();
    }
}

fn load(image: &CursorImage, [width, height]: [i32; 2]) -> Option<OwnedCursor> {
    // RT_CURSOR starts with LOCALHEADER (two little-endian WORDs), followed by the PNG.
    // The DWORD vector gives the buffer the alignment required by Win32.
    let png = image.png();
    let [x, y] = image.hotspot();
    let mut words = Vec::with_capacity(1 + png.len().div_ceil(4));
    words.push(u32::from(x) | (u32::from(y) << 16));
    words.extend(png.chunks(4).map(|bytes| {
        let mut word = [0; 4];
        word[..bytes.len()].copy_from_slice(bytes);
        u32::from_le_bytes(word)
    }));
    // SAFETY: the vector has enough initialized bytes, lives through the call and supplies a
    // DWORD-aligned cursor resource. A malformed PNG is rejected by Win32.
    let bits = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), png.len() + 4) };
    // SAFETY: Win32 reads the resource during this call and hands back an owned handle.
    unsafe { CreateIconFromResourceEx(bits, false, 0x0003_0000, width, height, LR_DEFAULTCOLOR) }
        .log_err()
        .map(|icon| OwnedCursor(HCURSOR(icon.0)))
}

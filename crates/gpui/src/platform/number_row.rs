//! BUBBLE: positions physiques de la rangée des chiffres, au sens de `KeyboardEvent.code`.
//! Référence des correspondances natives : Chromium, `ui/events/keycodes/dom/dom_code_data.inc`.

/// Convertit les bits de scan du `lParam` de `WM_KEYDOWN` (bit d’extension compris).
pub fn from_windows_lparam(lparam: isize) -> Option<u8> {
    match (lparam >> 16) & 0x1ff {
        scan @ 0x02..=0x0d => Some((scan - 0x02) as u8),
        _ => None,
    }
}

/// Convertit le code de `wl_keyboard.key`, avant son décalage XKB.
pub fn from_evdev(code: u32) -> Option<u8> {
    match code {
        2..=13 => Some((code - 2) as u8),
        _ => None,
    }
}

/// Convertit le nom de position XKB, indépendant du numéro choisi par le serveur X11.
pub fn from_xkb_name(name: &str) -> Option<u8> {
    match name.as_bytes() {
        [b'A', b'E', b'0', digit @ b'1'..=b'9'] => Some(digit - b'1'),
        b"AE10" => Some(9),
        b"AE11" => Some(10),
        b"AE12" => Some(11),
        _ => None,
    }
}

/// Convertit le code matériel `NSEvent.keyCode`.
pub fn from_macos_key_code(code: u16) -> Option<u8> {
    match code {
        0x12 => Some(0),
        0x13 => Some(1),
        0x14 => Some(2),
        0x15 => Some(3),
        0x17 => Some(4),
        0x16 => Some(5),
        0x1a => Some(6),
        0x1c => Some(7),
        0x19 => Some(8),
        0x1d => Some(9),
        0x1b => Some(10),
        0x18 => Some(11),
        _ => None,
    }
}

/// Convertit le `code` d’un événement clavier du navigateur.
pub fn from_dom_code(code: &str) -> Option<u8> {
    match code.as_bytes() {
        [b'D', b'i', b'g', b'i', b't', digit @ b'1'..=b'9'] => Some(digit - b'1'),
        b"Digit0" => Some(9),
        b"Minus" => Some(10),
        b"Equal" => Some(11),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_positions_agree_across_backends() {
        let codes = [
            ("Digit1", 0x02, "AE01", 0x12),
            ("Digit2", 0x03, "AE02", 0x13),
            ("Digit3", 0x04, "AE03", 0x14),
            ("Digit4", 0x05, "AE04", 0x15),
            ("Digit5", 0x06, "AE05", 0x17),
            ("Digit6", 0x07, "AE06", 0x16),
            ("Digit7", 0x08, "AE07", 0x1a),
            ("Digit8", 0x09, "AE08", 0x1c),
            ("Digit9", 0x0a, "AE09", 0x19),
            ("Digit0", 0x0b, "AE10", 0x1d),
            ("Minus", 0x0c, "AE11", 0x1b),
            ("Equal", 0x0d, "AE12", 0x18),
        ];
        for (index, (dom, scan, xkb, macos)) in (0..12).zip(codes) {
            assert_eq!(from_dom_code(dom), Some(index), "{dom}");
            assert_eq!(
                from_windows_lparam(((scan as isize) << 16) | 1),
                Some(index)
            );
            assert_eq!(from_evdev(scan), Some(index));
            assert_eq!(from_xkb_name(xkb), Some(index));
            assert_eq!(from_macos_key_code(macos), Some(index));
        }
    }

    #[test]
    fn non_row_keys_and_missing_codes_do_not_match() {
        for code in [
            "Numpad1",
            "NumpadSubtract",
            "NumpadEqual",
            "",
            "&",
            "1",
            "Digit10",
        ] {
            assert_eq!(from_dom_code(code), None);
        }
        for lparam in [0, 0x01_0001, 0x0e_0001, 0x4f_0001, 0x4a_0001, 0x102_0001] {
            assert_eq!(from_windows_lparam(lparam), None);
        }
        assert_eq!(from_windows_lparam(0x400b_0001), Some(9));
        for code in [0, 1, 14, 79, 74, 117, u32::MAX] {
            assert_eq!(from_evdev(code), None);
        }
        for name in ["", "AE00", "AE13", "KP1", "KPSU", "KPEQ"] {
            assert_eq!(from_xkb_name(name), None);
        }
        for code in [0x0a, 0x4e, 0x51, 0x53, u16::MAX] {
            assert_eq!(from_macos_key_code(code), None);
        }
    }
}

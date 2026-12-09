use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::Path};

pub(super) fn media_type(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "gif" => Some("image/gif"),
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        _ => None,
    }
}

pub(super) fn read_image(
    file: File,
    media_type: &str,
    max_bytes: u64,
    model_supports_images: bool,
) -> Result<Value, String> {
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let check_size = |size| {
        if size > max_bytes {
            Err(format!(
                "Image file too large: {size} bytes (max: {max_bytes} bytes)."
            ))
        } else {
            Ok(())
        }
    };
    check_size(size)?;
    if !model_supports_images {
        return Err("Current model does not support image input".into());
    }
    let mut bytes = Vec::new();
    // Bound the actual read as well: the file can grow after metadata().
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    check_size(bytes.len() as u64)?;
    Ok(
        json!([{"type":"text", "text":"Successfully read image"}, {"type":"image", "mediaType":media_type, "data": STANDARD.encode(bytes)}]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_only_cline_image_extensions() {
        for (path, expected) in [
            ("a.GIF", "image/gif"),
            ("a.png", "image/png"),
            ("a.JPG", "image/jpeg"),
            ("a.jPeG", "image/jpeg"),
            ("a.webp", "image/webp"),
        ] {
            assert_eq!(media_type(Path::new(path)), Some(expected));
        }
        assert_eq!(media_type(Path::new("a.png.txt")), None);
        assert_eq!(media_type(Path::new("a.svg")), None);
    }

    #[test]
    fn checks_size_then_capability_and_encodes_exact_bytes() {
        let path = std::env::temp_dir().join(format!("sontoloyo-image-{}.png", std::process::id()));
        std::fs::write(&path, [0xff, 0]).unwrap();
        let run =
            |max, supports| read_image(File::open(&path).unwrap(), "image/png", max, supports);
        assert_eq!(
            run(1, false).unwrap_err(),
            "Image file too large: 2 bytes (max: 1 bytes)."
        );
        assert_eq!(
            run(2, false).unwrap_err(),
            "Current model does not support image input"
        );
        assert_eq!(
            run(2, true).unwrap(),
            json!([{"type":"text","text":"Successfully read image"},{"type":"image","mediaType":"image/png","data":"/wA="}])
        );
        std::fs::remove_file(path).unwrap();
    }
}

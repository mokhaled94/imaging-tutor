"""Turn an upload into a clean PNG. Only pixels leave this module, never metadata."""

import io

import numpy as np
import pydicom
from PIL import Image, ImageOps
from pydicom.pixels import apply_modality_lut, apply_voi_lut

MAX_SIDE = 1280
MAX_PIXELS = 50_000_000


class ImageError(ValueError):
    pass


def is_dicom(data: bytes) -> bool:
    return data[128:132] == b"DICM"


def dicom_to_image(data: bytes) -> Image.Image:
    try:
        ds = pydicom.dcmread(io.BytesIO(data))
        # Names can be drawn into the pixels, where removing metadata does not help.
        if str(ds.get("BurnedInAnnotation", "NO")).upper() == "YES":
            raise ImageError("This DICOM file says it has text burned into the image.")
        size = int(ds.Rows) * int(ds.Columns) * int(ds.get("NumberOfFrames") or 1)
        if size > MAX_PIXELS:
            raise ImageError("This DICOM file is too large. Upload a single slice.")
        pixels = ds.pixel_array
        if int(ds.get("NumberOfFrames") or 1) > 1:
            pixels = pixels[len(pixels) // 2]  # middle frame
        if int(ds.SamplesPerPixel) == 3:
            return Image.fromarray(pixels.astype(np.uint8), "RGB")
        # Stored values -> Hounsfield units (for CT) -> the display window set by the scanner.
        values = apply_voi_lut(apply_modality_lut(pixels, ds), ds).astype(np.float32)
    except ImageError:
        raise
    except Exception as exc:  # pydicom raises many types on malformed files
        raise ImageError("This DICOM file has no readable image.") from exc
    low, high = float(values.min()), float(values.max())
    grey = (values - low) / (high - low) * 255 if high > low else np.zeros_like(values)
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":
        grey = 255 - grey  # in MONOCHROME1 low values are bright
    return Image.fromarray(grey.astype(np.uint8))


def photo_to_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"])
        if image.width * image.height > MAX_PIXELS:
            raise ImageError("This image is too large.")
        return ImageOps.exif_transpose(image).convert("RGB")
    except ImageError:
        raise
    except Exception as exc:
        raise ImageError("Upload a DICOM, PNG, JPEG or WebP image.") from exc


def to_clean_png(data: bytes) -> bytes:
    image = dicom_to_image(data) if is_dicom(data) else photo_to_image(data)
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    clean = Image.new(image.mode, image.size)  # a new image carries no EXIF or text chunks
    clean.paste(image)
    out = io.BytesIO()
    clean.save(out, "PNG")
    return out.getvalue()

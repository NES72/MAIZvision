const THUMBNAIL_MAX_SIDE = 320;
const THUMBNAIL_QUALITY = 0.72;

export function blobToFile(blob: Blob, filename: string): File {
  return new File([blob], filename, { type: blob.type || "image/jpeg" });
}

export async function createThumbnail(
  source: Blob,
  maxSide = THUMBNAIL_MAX_SIDE,
): Promise<Blob | undefined> {
  try {
    const bitmap = await createImageBitmap(source);
    const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) {
      bitmap.close();
      return undefined;
    }
    context.drawImage(bitmap, 0, 0, width, height);
    bitmap.close();

    return await new Promise<Blob | undefined>((resolve) => {
      canvas.toBlob(
        (blob) => resolve(blob ?? undefined),
        "image/jpeg",
        THUMBNAIL_QUALITY,
      );
    });
  } catch {
    return undefined;
  }
}

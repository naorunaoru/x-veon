/**
 * Loads and decodes a stored thumbnail before its tile switches to it, so the tile's <img> shows it at
 * once instead of going blank or staying on the old image while it loads. A failed decode is ignored:
 * the <img> then loads the URL itself.
 */
export async function preloadThumbnail(url: string): Promise<void> {
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch {
    // The <img> shows it as it loads.
  }
}

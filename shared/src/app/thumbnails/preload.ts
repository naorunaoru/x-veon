/**
 * Loads and decodes a stored thumbnail before its tile switches to it, so the tile's <img> shows it at
 * once instead of going blank or staying on the old image while it loads. A failed decode is ignored:
 * the <img> then loads the URL itself.
 */

/**
 * The longest a preload waits for its decode. A page that isn't painting (a hidden tab or window)
 * leaves decode() pending until its next frame, and nobody sees that tile switch anyway.
 */
export const PRELOAD_WAIT_MS = 500;

export async function preloadThumbnail(url: string): Promise<void> {
  const image = new Image();
  image.src = url;
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([
      image.decode(),
      new Promise<void>((resolve) => { timer = setTimeout(resolve, PRELOAD_WAIT_MS); }),
    ]);
  } catch {
    // The <img> shows it as it loads.
  } finally {
    clearTimeout(timer);
  }
}

import { useEffect, useRef } from 'react';
import type { CSSProperties } from 'react';
import { attachLiveCanvas } from '@/app/services/live-thumbnail';

// A photo's live render, drawn over its stored thumbnail. Mount it only while useLiveThumbnail offers
// the photo (live, or being saved after it was left); unmounting detaches it. Undrawn, a canvas is
// transparent, so the thumbnail shows through.
export function LiveThumbnailCanvas({ fileId, className, style }: { fileId: string; className?: string; style?: CSSProperties }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => attachLiveCanvas(ref.current!, fileId), [fileId]);
  return <canvas ref={ref} className={className} style={style} aria-hidden />;
}

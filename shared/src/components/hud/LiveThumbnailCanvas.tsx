import { useEffect, useRef } from 'react';
import type { CSSProperties } from 'react';
import { attachLiveCanvas } from '@/app/services/live-thumbnail';

// The live render of the open photo, drawn over the stored thumbnail. Mount it only while the photo
// is live; unmounting detaches it. Undrawn, a canvas is transparent, so the thumbnail shows through.
export function LiveThumbnailCanvas({ className, style }: { className?: string; style?: CSSProperties }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => attachLiveCanvas(ref.current!), []);
  return <canvas ref={ref} className={className} style={style} aria-hidden />;
}

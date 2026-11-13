import { useEffect, useMemo } from "react";

interface ThumbnailImageProps {
  blob: Blob;
  alt: string;
}

export function ThumbnailImage({ blob, alt }: ThumbnailImageProps) {
  const url = useMemo(() => URL.createObjectURL(blob), [blob]);

  useEffect(() => () => URL.revokeObjectURL(url), [url]);

  return <img alt={alt} src={url} />;
}

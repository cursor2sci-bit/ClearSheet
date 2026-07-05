import type { ReactNode } from "react";

const URL_RE = /(https?:\/\/[^\s<>"']+)/g;

type Props = {
  text: string;
  className?: string;
  linkClassName?: string;
};

/** Renders plain text with http(s) URLs as clickable links. */
export default function LinkifiedText({
  text,
  className,
  linkClassName = "font-medium text-indigo-700 underline hover:text-indigo-900",
}: Props) {
  const nodes: ReactNode[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = URL_RE.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const url = match[1];
    nodes.push(
      <a
        key={`url-${key++}`}
        href={url}
        target="_blank"
        rel="noopener noreferrer"
        className={linkClassName}
      >
        {url}
      </a>
    );
    lastIndex = match.index + url.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  if (nodes.length === 0) {
    return <span className={className}>{text}</span>;
  }

  return <span className={className}>{nodes}</span>;
}

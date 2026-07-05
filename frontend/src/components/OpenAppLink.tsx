import { appOrigin } from "../lib/api";

type Props = {
  className?: string;
  label?: string;
};

/** Primary button-style link to open ClearSheet in the browser. */
export default function OpenAppLink({
  className = "inline-flex items-center justify-center rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700",
  label = "Open ClearSheet",
}: Props) {
  const url = appOrigin();
  return (
    <a href={url} className={className}>
      {label} ({url.replace(/^https?:\/\//, "")})
    </a>
  );
}

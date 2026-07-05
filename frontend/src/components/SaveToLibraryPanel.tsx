import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { createFolder, listFolders, type Folder } from "../lib/api";

type Props = {
  enabled: boolean;
  onEnabledChange: (v: boolean) => void;
  folderId: number | null;
  onFolderIdChange: (id: number | null) => void;
  saved?: boolean;
  /** When true, only show folder picker (no enable checkbox). */
  folderPickerOnly?: boolean;
};

export default function SaveToLibraryPanel({
  enabled,
  onEnabledChange,
  folderId,
  onFolderIdChange,
  saved,
  folderPickerOnly = false,
}: Props) {
  const [folders, setFolders] = useState<Folder[]>([]);
  const [newFolder, setNewFolder] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!enabled && !folderPickerOnly) return;
    listFolders()
      .then(setFolders)
      .catch(() => setFolders([]));
  }, [enabled, saved, folderPickerOnly]);

  const handleCreateFolder = async () => {
    const name = newFolder.trim();
    if (!name) return;
    setBusy(true);
    try {
      const folder = await createFolder(name);
      setFolders((prev) => [...prev, folder].sort((a, b) => a.name.localeCompare(b.name)));
      onFolderIdChange(folder.id);
      setNewFolder("");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="mx-auto max-w-md rounded-xl border border-indigo-100 bg-indigo-50/50 px-4 py-3">
      {!folderPickerOnly && (
        <label className="flex cursor-pointer items-center gap-2 text-sm font-medium text-slate-700">
          <input
            type="checkbox"
            checked={enabled}
            onChange={(e) => onEnabledChange(e.target.checked)}
            className="rounded border-slate-300"
          />
          Save to library
        </label>
      )}

      {folderPickerOnly && !saved && (
        <p className="text-sm font-medium text-slate-700">Choose a folder (optional)</p>
      )}

      {saved && (
        <p className="mt-2 text-xs text-emerald-700">
          Saved to{" "}
          {folderId != null
            ? folders.find((f) => f.id === folderId)?.name ?? "your library"
            : "your library"}
          .{" "}
          <Link to="/library" className="font-medium underline">
            View library
          </Link>
        </p>
      )}

      {(enabled || folderPickerOnly) && !saved && (
        <div className="mt-3 space-y-2">
          <select
            value={folderId ?? ""}
            onChange={(e) =>
              onFolderIdChange(e.target.value ? Number(e.target.value) : null)
            }
            className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm"
          >
            <option value="">No folder</option>
            {folders.map((f) => (
              <option key={f.id} value={f.id}>
                {f.name}
              </option>
            ))}
          </select>
          <div className="flex gap-2">
            <input
              type="text"
              placeholder="New folder name"
              value={newFolder}
              onChange={(e) => setNewFolder(e.target.value)}
              className="min-w-0 flex-1 rounded-lg border border-slate-200 px-3 py-2 text-sm"
            />
            <button
              type="button"
              disabled={busy || !newFolder.trim()}
              onClick={handleCreateFolder}
              className="shrink-0 rounded-lg bg-white px-3 py-2 text-sm font-medium text-indigo-700 ring-1 ring-indigo-200 disabled:opacity-50"
            >
              Add
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

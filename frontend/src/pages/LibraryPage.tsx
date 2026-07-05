import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import ComparisonView from "../components/ComparisonView";
import {
  createFolder,
  deleteFolder,
  deleteWorksheet,
  downloadBlob,
  exportWorksheetsPdf,
  fetchWorksheetAsset,
  listFolders,
  listWorksheets,
  updateFolder,
  updateWorksheet,
  type Folder,
  type WorksheetMeta,
} from "../lib/api";

export default function LibraryPage() {
  const [folders, setFolders] = useState<Folder[]>([]);
  const [worksheets, setWorksheets] = useState<WorksheetMeta[]>([]);
  const [selectedFolderId, setSelectedFolderId] = useState<number | null>(null);
  const [search, setSearch] = useState("");
  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set());
  const [openId, setOpenId] = useState<number | null>(null);
  const [openUrls, setOpenUrls] = useState<{ original: string; cleaned: string } | null>(null);
  const [thumbs, setThumbs] = useState<Record<number, string>>({});
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [newFolderName, setNewFolderName] = useState("");
  const [renamingId, setRenamingId] = useState<number | null>(null);
  const [renameValue, setRenameValue] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [f, w] = await Promise.all([
        listFolders(),
        listWorksheets(selectedFolderId, search || undefined),
      ]);
      setFolders(f);
      setWorksheets(w);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load library.");
    } finally {
      setLoading(false);
    }
  }, [selectedFolderId, search]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    const urls: string[] = [];
    worksheets.forEach((w) => {
      fetchWorksheetAsset(w.id, "thumbnail")
        .then((blob) => {
          const url = URL.createObjectURL(blob);
          urls.push(url);
          setThumbs((prev) => ({ ...prev, [w.id]: url }));
        })
        .catch(() => {});
    });
    return () => urls.forEach((u) => URL.revokeObjectURL(u));
  }, [worksheets]);

  useEffect(() => {
    if (openId == null) {
      if (openUrls) {
        URL.revokeObjectURL(openUrls.original);
        URL.revokeObjectURL(openUrls.cleaned);
        setOpenUrls(null);
      }
      return;
    }
    let cancelled = false;
    Promise.all([
      fetchWorksheetAsset(openId, "original"),
      fetchWorksheetAsset(openId, "cleaned"),
    ])
      .then(([orig, clean]) => {
        if (cancelled) return;
        setOpenUrls({
          original: URL.createObjectURL(orig),
          cleaned: URL.createObjectURL(clean),
        });
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Could not open worksheet."));
    return () => {
      cancelled = true;
    };
  }, [openId]);

  const toggleSelect = (id: number) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleCreateFolder = async () => {
    const name = newFolderName.trim();
    if (!name) return;
    await createFolder(name);
    setNewFolderName("");
    load();
  };

  const handleDeleteWorksheet = async (id: number) => {
    if (!confirm("Delete this worksheet from your library?")) return;
    await deleteWorksheet(id);
    setSelectedIds((prev) => {
      const next = new Set(prev);
      next.delete(id);
      return next;
    });
    if (openId === id) setOpenId(null);
    load();
  };

  const handleExport = async () => {
    if (selectedIds.size === 0) return;
    const blob = await exportWorksheetsPdf([...selectedIds]);
    downloadBlob(blob, "clearsheet-export.pdf");
  };

  const handleRename = async (id: number) => {
    const title = renameValue.trim();
    if (!title) return;
    await updateWorksheet(id, { title });
    setRenamingId(null);
    load();
  };

  const handleRenameFolder = async (folder: Folder) => {
    const name = prompt("Folder name", folder.name);
    if (!name?.trim()) return;
    await updateFolder(folder.id, name.trim());
    load();
  };

  const handleDeleteFolder = async (id: number) => {
    if (!confirm("Delete this folder? Worksheets will be kept but moved to All.")) return;
    await deleteFolder(id);
    if (selectedFolderId === id) setSelectedFolderId(null);
    load();
  };

  const openWorksheet = worksheets.find((w) => w.id === openId);

  return (
    <div className="flex flex-col gap-6 lg:flex-row">
      <aside className="w-full shrink-0 lg:w-56">
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-500">
          Folders
        </h2>
        <ul className="space-y-1">
          <li>
            <button
              type="button"
              onClick={() => setSelectedFolderId(null)}
              className={`w-full rounded-lg px-3 py-2 text-left text-sm ${
                selectedFolderId === null
                  ? "bg-indigo-100 font-medium text-indigo-800"
                  : "text-slate-700 hover:bg-slate-100"
              }`}
            >
              All worksheets
            </button>
          </li>
          {folders.map((f) => (
            <li key={f.id} className="group flex items-center gap-1">
              <button
                type="button"
                onClick={() => setSelectedFolderId(f.id)}
                className={`min-w-0 flex-1 rounded-lg px-3 py-2 text-left text-sm ${
                  selectedFolderId === f.id
                    ? "bg-indigo-100 font-medium text-indigo-800"
                    : "text-slate-700 hover:bg-slate-100"
                }`}
              >
                {f.name}
              </button>
              <button
                type="button"
                title="Rename folder"
                onClick={() => handleRenameFolder(f)}
                className="hidden rounded px-1 text-xs text-slate-400 group-hover:inline hover:text-indigo-600"
              >
                ✎
              </button>
              <button
                type="button"
                title="Delete folder"
                onClick={() => handleDeleteFolder(f.id)}
                className="hidden rounded px-1 text-xs text-slate-400 group-hover:inline hover:text-red-600"
              >
                ✕
              </button>
            </li>
          ))}
        </ul>
        <div className="mt-4 flex gap-2">
          <input
            type="text"
            placeholder="New folder"
            value={newFolderName}
            onChange={(e) => setNewFolderName(e.target.value)}
            className="min-w-0 flex-1 rounded-lg border border-slate-200 px-2 py-1.5 text-sm"
          />
          <button
            type="button"
            onClick={handleCreateFolder}
            className="rounded-lg bg-indigo-600 px-2 py-1.5 text-xs font-medium text-white"
          >
            Add
          </button>
        </div>
      </aside>

      <div className="min-w-0 flex-1">
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <input
            type="search"
            placeholder="Search by title…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="rounded-lg border border-slate-200 px-3 py-2 text-sm"
          />
          {selectedIds.size > 0 && (
            <button
              type="button"
              onClick={handleExport}
              className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white"
            >
              Export {selectedIds.size} as PDF
            </button>
          )}
          <Link to="/" className="text-sm text-indigo-600 hover:underline">
            Clean new worksheet
          </Link>
        </div>
        <p className="mb-4 text-xs text-slate-400">
          Your library is stored on the server — sign in and a network connection are required to
          browse or download saved worksheets.
        </p>

        {error && (
          <p className="mb-4 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{error}</p>
        )}

        {loading ? (
          <p className="text-sm text-slate-500">Loading library…</p>
        ) : worksheets.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-slate-200 bg-white px-6 py-16 text-center">
            <p className="text-lg font-medium text-slate-700">No worksheets yet</p>
            <p className="mt-2 text-sm text-slate-500">
              Clean a worksheet and enable &quot;Save to library&quot; to build your collection.
            </p>
            <Link
              to="/"
              className="mt-4 inline-block rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white"
            >
              Upload a worksheet
            </Link>
          </div>
        ) : (
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
            {worksheets.map((w) => (
              <article
                key={w.id}
                className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm"
              >
                <div className="relative aspect-[4/3] bg-slate-100">
                  {thumbs[w.id] ? (
                    <img
                      src={thumbs[w.id]}
                      alt=""
                      className="h-full w-full object-contain p-2"
                    />
                  ) : (
                    <div className="flex h-full items-center justify-center text-xs text-slate-400">
                      Preview
                    </div>
                  )}
                  <input
                    type="checkbox"
                    checked={selectedIds.has(w.id)}
                    onChange={() => toggleSelect(w.id)}
                    className="absolute left-2 top-2 h-4 w-4 rounded"
                  />
                </div>
                <div className="space-y-2 p-3">
                  {renamingId === w.id ? (
                    <div className="flex gap-1">
                      <input
                        value={renameValue}
                        onChange={(e) => setRenameValue(e.target.value)}
                        className="min-w-0 flex-1 rounded border px-2 py-1 text-sm"
                      />
                      <button
                        type="button"
                        onClick={() => handleRename(w.id)}
                        className="text-xs text-indigo-600"
                      >
                        Save
                      </button>
                    </div>
                  ) : (
                    <h3 className="truncate text-sm font-medium text-slate-800" title={w.title}>
                      {w.title}
                    </h3>
                  )}
                  <p className="text-xs text-slate-500">
                    {new Date(w.created_at).toLocaleDateString()}
                    {w.quality_score > 0 && ` · ${w.quality_score.toFixed(0)}% confidence`}
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => setOpenId(w.id)}
                      className="rounded bg-indigo-50 px-2 py-1 text-xs font-medium text-indigo-700"
                    >
                      Open
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setRenamingId(w.id);
                        setRenameValue(w.title);
                      }}
                      className="rounded bg-slate-50 px-2 py-1 text-xs text-slate-600"
                    >
                      Rename
                    </button>
                    <select
                      value={w.folder_id ?? ""}
                      onChange={(e) =>
                        updateWorksheet(w.id, {
                          folder_id: e.target.value ? Number(e.target.value) : null,
                        }).then(load)
                      }
                      className="rounded border border-slate-200 px-1 py-1 text-xs"
                    >
                      <option value="">No folder</option>
                      {folders.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.name}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      onClick={() => handleDeleteWorksheet(w.id)}
                      className="rounded bg-red-50 px-2 py-1 text-xs text-red-600"
                    >
                      Delete
                    </button>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}

        {openId != null && openWorksheet && openUrls && (
          <div className="fixed inset-0 z-50 overflow-y-auto bg-black/50 p-4">
            <div className="mx-auto max-w-6xl rounded-2xl bg-white p-4 shadow-xl sm:p-6">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="text-lg font-semibold text-slate-800">{openWorksheet.title}</h2>
                <button
                  type="button"
                  onClick={() => setOpenId(null)}
                  className="rounded-lg px-3 py-1 text-sm text-slate-500 hover:bg-slate-100"
                >
                  Close
                </button>
              </div>
              <ComparisonView originalUrl={openUrls.original} cleanedUrl={openUrls.cleaned} />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

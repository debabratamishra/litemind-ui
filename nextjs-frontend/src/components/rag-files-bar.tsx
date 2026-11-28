'use client';

import * as React from 'react';
import { FileText } from 'lucide-react';
import { getRagFiles } from '@/lib/api';
import { useAppStore } from '@/lib/store';

/**
 * Lists the documents currently indexed in the knowledge base, directly above
 * the chat input, so it is visible which files the assistant can answer from.
 *
 * State lives in the store (``ragFiles``) because the Settings → Knowledge Base
 * section writes it on upload/delete; this bar only fills it in when it is
 * still empty (i.e. the panel has never been opened this session).
 */
export function RagFilesBar() {
  const ragFiles = useAppStore((s) => s.ragFiles);
  const setRagFiles = useAppStore((s) => s.setRagFiles);

  // Fetch-on-mount; the store setter only runs when the list is still empty.
  React.useEffect(() => {
    if (ragFiles.length > 0) return;
    let cancelled = false;
    getRagFiles()
      .then((res) => {
        if (!cancelled) setRagFiles(res.files ?? []);
      })
      .catch(() => { /* no bar rather than an error toast */ });
    return () => { cancelled = true; };
  }, [ragFiles.length, setRagFiles]);

  if (ragFiles.length === 0) return null;

  const shown = ragFiles.slice(0, 3);
  const extra = ragFiles.length - shown.length;

  return (
    <div className="mb-2 flex flex-wrap items-center gap-1.5" aria-label="Knowledge base files">
      {shown.map((f) => (
        <span
          key={f.filename}
          className="flex max-w-[220px] items-center gap-1.5 rounded-md bg-secondary px-2 py-0.5 text-xs text-secondary-foreground"
        >
          <FileText className="h-3 w-3 shrink-0 text-muted-foreground" aria-hidden="true" />
          <span className="truncate">{f.filename}</span>
        </span>
      ))}
      {extra > 0 && (
        <span className="text-xs text-muted-foreground" title={ragFiles.slice(3).map((f) => f.filename).join(', ')}>
          +{extra} more
        </span>
      )}
    </div>
  );
}
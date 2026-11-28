import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { RagFilesBar } from './rag-files-bar';
import { useAppStore } from '@/lib/store';

const fetchMock = vi.fn();
vi.stubGlobal('fetch', fetchMock);

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('RagFilesBar', () => {
  beforeEach(() => {
    fetchMock.mockReset();
    useAppStore.setState({ ragFiles: [] });
  });

  it('renders nothing when the knowledge base is empty', async () => {
    fetchMock.mockResolvedValue(jsonResponse({ files: [] }));
    const { container } = render(<RagFilesBar />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    expect(container.textContent).toBe('');
  });

  it('lists indexed filenames and collapses the overflow', async () => {
    useAppStore.setState({
      ragFiles: [
        { filename: 'a.pdf', size: 1, indexed: true },
        { filename: 'b.pdf', size: 1, indexed: true },
        { filename: 'c.pdf', size: 1, indexed: true },
        { filename: 'd.pdf', size: 1, indexed: true },
        { filename: 'e.pdf', size: 1, indexed: true },
      ],
    });

    render(<RagFilesBar />);

    expect(screen.getByText('a.pdf')).toBeDefined();
    expect(screen.getByText('+2 more')).toBeDefined();
    expect(screen.queryByText('e.pdf')).toBeNull();
  });
});
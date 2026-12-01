import { download, downloadable } from '../../data';

export const dynamic = 'force-static';

export function generateStaticParams() {
  return downloadable.map((file) => ({ file }));
}

export async function GET(
  _request: Request,
  context: { params: Promise<{ file: string }> },
) {
  const { file } = await context.params;
  if (!downloadable.some((name) => name === file))
    return new Response(null, { status: 404 });
  return new Response(download(file), {
    headers: {
      'Content-Type': file.endsWith('.csv')
        ? 'text/csv; charset=utf-8'
        : 'application/json',
    },
  });
}

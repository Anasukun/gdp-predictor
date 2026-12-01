import type { Metadata } from 'next';
import './styles.css';

export const metadata: Metadata = {
  title: 'Malaysia GDP Explorer',
  description:
    'Explore Malaysia’s GDP outlook, test assumptions and compare real and potential growth.',
};

export default function Layout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en-MY">
      <body>{children}</body>
    </html>
  );
}

import type { Metadata } from "next";
import { Inter, Noto_Sans_Arabic } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const notoArabic = Noto_Sans_Arabic({
  subsets: ["arabic"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-arabic",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Arabic ASR Phase 2 — Whisper vs. ArTST",
  description:
    "Side-by-side Arabic speech recognition comparing N-Shot Whisper-small (Track A) and ArTST SpeechT5 (Track B) with shared normalization and latency metrics.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${notoArabic.variable}`}>
      <body className="min-h-screen bg-[#f7f7f8] font-sans text-zinc-900 antialiased">
        {children}
      </body>
    </html>
  );
}

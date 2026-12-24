import type { Metadata } from "next";
import { Fraunces, Plus_Jakarta_Sans, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  variable: "--font-sans",
  display: "swap",
});

const fraunces = Fraunces({
  subsets: ["latin"],
  variable: "--font-display",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "FurGood AI | PetFinder.my Edge Vision, Shelter Twins & Equity Triage",
  description:
    "Zero-cost browser ONNX + Multimodal LightGBM rescue studio, PetFinder.my embeddable triage widget, and anti-abuse fundraising platform.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${plusJakarta.variable} ${fraunces.variable} ${jetbrainsMono.variable}`}
    >
      <body className="min-h-screen bg-[#FFFBF4] font-sans text-[#0F2F28] antialiased selection:bg-teal-200 selection:text-[#0F2F28]">
        {children}
      </body>
    </html>
  );
}

import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "KWS Classifier",
  description: "Keyword spotting: say a word and a neural network tells you which one it heard.",
};

export const viewport: Viewport = {
  colorScheme: "dark",
  themeColor: "#0b0d14",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

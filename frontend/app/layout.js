import "./globals.css";

export const metadata = {
  title: "Kachuwa | Nepali ↔ English PDF Translation",
  description:
    "Extract selectable text from PDFs and translate between Nepali and English with a local open-source model.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}

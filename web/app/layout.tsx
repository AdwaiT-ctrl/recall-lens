import type { Metadata } from "next";
import "@fontsource-variable/ibm-plex-sans/index.css";
import "@fontsource-variable/manrope/index.css";
import "./style.css";
export const metadata: Metadata = {
  title: "RecallLens · Product review",
  description:
    "Search U.S. consumer product recall notices using a model number or an on-device photo comparison.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

import { notFound } from "next/navigation";
import Page from "@/components/Page";
import SampleCase from "@/components/SampleCase";
import { SAVED_EXAMPLES } from "@/lib/examples";

export const dynamicParams = false;
export const generateStaticParams = () => SAVED_EXAMPLES.map(({ id }) => ({ id }));

export default async function SamplePage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const example = SAVED_EXAMPLES.find((item) => item.id === id);
  if (!example) notFound();
  return <Page><SampleCase example={example} /></Page>;
}

import React from 'react';
import useBrokenLinks from '@docusaurus/useBrokenLinks';

/** Anchor of one entry on the References page; registered so the link check knows it. */
export default function Ref({id}) {
  useBrokenLinks().collectAnchor(id);
  return <span id={id} style={{scrollMarginTop: '5rem'}} />;
}

import React from 'react';
import clsx from 'clsx';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import Layout from '@theme/Layout';
import useBaseUrl from '@docusaurus/useBaseUrl';
import Heading from '@theme/Heading';
import CardGrid from '@site/src/components/CardGrid';
import styles from './index.module.css';

const CARDS = [
  {
    emoji: '🚀',
    title: 'Getting Started',
    description: 'Install FFTjax and run your first FFT-based homogenization.',
    to: '/documentation/installation',
  },
  {
    emoji: '📖',
    title: 'Theory',
    description: 'Background on FFT-based homogenization and the underlying theory.',
    to: '/documentation/theory',
  },
  {
    emoji: '🧪',
    title: 'Examples',
    description: 'Worked examples demonstrating FFTjax in practice.',
    to: '/documentation/examples',
  },
  {
    emoji: '⚡',
    title: 'Benchmark',
    description: "Check FFTjax's performance on your hardware, CPU or GPU.",
    to: '/documentation/benchmark',
  },
];

function HomepageHeader() {
  const {siteConfig} = useDocusaurusContext();
  return (
    <header className={clsx('hero hero--primary', styles.heroBanner)}>
      <div className={clsx('container', styles.heroInner)}>
        {/* animated logo; the assembled still for prefers-reduced-motion */}
        <picture>
          <source
            srcSet={useBaseUrl('/img/fftjax_logo_assembled.png')}
            media="(prefers-reduced-motion: reduce)"
          />
          <img
            className={styles.heroLogo}
            src={useBaseUrl('/img/fftjax_logo_assembling.gif')}
            width="514"
            height="443"
            alt="FFTjax logo assembling from voxels"
          />
        </picture>
        <div>
          <Heading as="h1" className="hero__title">
            {siteConfig.title}
          </Heading>
          <p className="hero__subtitle" style={{whiteSpace: 'pre-line'}}>{siteConfig.tagline}</p>
        </div>
      </div>
    </header>
  );
}



export default function Home() {
  const {siteConfig} = useDocusaurusContext();
  return (
    <Layout
      title={siteConfig.title}
      description={siteConfig.tagline.replace('\n', ' ')}>
      <HomepageHeader />
      <main>
        <CardGrid cards={CARDS} />
      </main>
    </Layout>
  );
}

// @ts-check
import {themes as prismThemes} from 'prism-react-renderer';
import prismGithubDimmed from './src/theme/prismGithubDimmed.js';

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: 'FFTjax',
  tagline: 'Fully differentiable, GPU-accelerated FFT-based homogenization in JAX\nfrom voxel microstructures to process–structure–property relationships',
  favicon: 'img/fftjax_icon.png',

  future: {
    v4: true,
  },

  url: 'https://choROPeNt.github.io',
  baseUrl: '/FFTjax/',

  organizationName: 'choROPeNt',
  projectName: 'FFTjax',
  deploymentBranch: 'gh-pages',
  trailingSlash: false,

  onBrokenLinks: 'throw',

  // .md files can contain angle-bracket text (e.g. from Python reprs/defaults)
  // that MDX misparses as unclosed JSX tags. 'detect' renders .md files as plain
  // Markdown (safe) while .mdx files (installation.mdx, benchmark.mdx) still get
  // full MDX for their component imports.
  markdown: {
    format: 'detect',
    hooks: {
      onBrokenMarkdownLinks: 'warn',
    },
  },

  i18n: {
    defaultLocale: 'en',
    locales: ['en'],
  },

  presets: [
    [
      'classic',
      /** @type {import('@docusaurus/preset-classic').Options} */
      ({
        docs: {
          path: 'docs/documentation',
          routeBasePath: 'documentation',
          sidebarPath: './sidebars.js',
          editUrl: 'https://github.com/choROPeNt/FFTjax/tree/main/docs/',
          remarkPlugins: [require('remark-math')],
          rehypePlugins: [require('rehype-katex')],
        },
        blog: false,
        theme: {
          customCss: './src/css/custom.css',
        },
      }),
    ],
  ],

  plugins: [
    [
      '@docusaurus/plugin-client-redirects',
      {
        // The theory part lived under /documentation/theorie until 2026-12.
        redirects: [
          {from: '/documentation/theorie', to: '/documentation/theory'},
          {from: '/documentation/theorie/operators', to: '/documentation/theory/foundations/operators'},
          {from: '/documentation/theorie/mechanical', to: '/documentation/theory/mechanics/formulations'},
          {from: '/documentation/theorie/damage', to: '/documentation/theory/coupled/fracture'},
          {from: '/documentation/theorie/thermal', to: '/documentation/theory/transport'},
          {from: '/documentation/theorie/descriptors', to: '/documentation/theory/data-driven/descriptors'},
        ],
      },
    ],
  ],

  stylesheets: [
    {
      href: 'https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css',
      type: 'text/css',
      integrity:
        'sha384-n8MVd4RsNIU0tAv4ct0nTaAbDJwPJzDEaqSD1odI+WdtXRGWt2kTvGFasHpSy3SV',
      crossorigin: 'anonymous',
    },
  ],

  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      colorMode: {
        respectPrefersColorScheme: true,
      },
      navbar: {
        title: 'FFTjax',
        logo: {
          alt: 'FFTjax Logo',
          src: 'img/fftjax_icon.png',
        },
        items: [
          {to: '/documentation', label: 'Documentation', position: 'left'},
          {
            href: 'https://github.com/choROPeNt/FFTjax',
            label: 'GitHub',
            position: 'right',
          },
        ],
      },
      footer: {
        style: 'dark',
        links: [
          {
            title: 'Docs',
            items: [
              {label: 'Getting Started', to: '/documentation/installation'},
              {label: 'Theory', to: '/documentation/theory'},
              {label: 'Examples', to: '/documentation/examples'},
              {label: 'Benchmark', to: '/documentation/benchmark'},
            ],
          },
          {
            title: 'More',
            items: [
              {label: 'GitHub', href: 'https://github.com/choROPeNt/FFTjax'},
            ],
          },
        ],
        copyright: `Copyright © ${new Date().getFullYear()} Christian Düreth. Documentation licensed under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, source code under Apache-2.0. Built with Docusaurus.`,
      },
      prism: {
        theme: prismThemes.github,
        darkTheme: prismGithubDimmed,
      },
    }),
};

export default config;

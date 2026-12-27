// @ts-check

/**
 * Sidebar for the "documentation" docs plugin instance (routeBasePath
 * 'documentation').
 *
 * @type {import('@docusaurus/plugin-content-docs').SidebarsConfig}
 */
const sidebars = {
  docsSidebar: [
    'installation',
    {
      type: 'category',
      label: 'Theory',
      link: {type: 'doc', id: 'theory/index'},
      items: [
        {
          type: 'category',
          label: 'I. Foundations',
          collapsed: false,
          items: [
            'theory/foundations/homogenization',
            'theory/foundations/discretization',
            'theory/foundations/operators',
            'theory/foundations/iterative-solvers',
          ],
        },
        {
          type: 'category',
          label: 'II. Mechanics',
          items: [
            'theory/mechanics/formulations',
            'theory/mechanics/mixed-bc',
            'theory/mechanics/material-models',
            'theory/mechanics/plasticity',
          ],
        },
        {
          type: 'category',
          label: 'III. Transport',
          items: ['theory/transport'],
        },
        {
          type: 'category',
          label: 'IV. Coupled Problems',
          items: [
            'theory/coupled/cure',
            'theory/coupled/fracture',
            'theory/coupled/permeation',
          ],
        },
        {
          type: 'category',
          label: 'V. Differentiable and Data-Driven',
          items: [
            'theory/data-driven/batching-decomposition',
            'theory/data-driven/differentiation',
            'theory/data-driven/descriptors',
            'theory/data-driven/surrogates',
          ],
        },
        'theory/references',
      ],
    },
    {
      type: 'category',
      label: 'Examples',
      link: {type: 'doc', id: 'examples/index'},
      items: [
        {
          type: 'category',
          label: 'Mechanical Solvers',
          items: [
            'examples/lin-elastic-strain',
            'examples/lin-elastic-strain-vmap',
            'examples/lin-elastic-mixed-bc',
            'examples/inelastic-j2',
          ],
        },
        {
          type: 'category',
          label: 'Damage & Fracture Solvers',
          items: [
            'examples/phase-field',
            'examples/phase-field-drucker-prager',
          ],
        },
        {
          type: 'category',
          label: 'Inverse Calibration',
          items: ['examples/inverse-calibration'],
        },
        {
          type: 'category',
          label: 'Thermal Conduction',
          items: ['examples/thermal-conduction'],
        },
        // Structure-Property is still a placeholder on the Examples page
        // (no doc page yet) -- add a matching category here once one exists.
      ],
    },
    'architecture',
    'benchmark',
  ],
};

export default sidebars;

# POWER website

## Structure

- `index.html` — page shell and static interface markup.
- `src/main.js` — existing application runtime, route content, 3D model library, and animation engine. The model and animation implementations are preserved as authored.
- `src/styles.css` — extracted page styles and Tailwind entry point.
- `public/` — static public assets.
- `reference/power_3d (2) (3).html` — untouched source reference.
- `dist/` — generated production build; do not edit by hand.

## Local development

```bash
npm install
npm run dev
```

## Production build

```bash
npm run build
npm run preview
```

Deploy the contents of `dist/`. Three.js and Tailwind are bundled locally. Brand fonts remain loaded from Google Fonts, as in the reference page.

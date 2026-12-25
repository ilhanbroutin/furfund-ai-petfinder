/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        paper: '#FFFFFF',
        tint: '#F2F5F7',
        rule: '#D8E0E6',
        ink: '#16202A',
        muted: '#526273',
        cobalt: {
          DEFAULT: '#1B4FD8',
          hover: '#1640B0',
          soft: '#EEF3FF',
        },
        marigold: {
          DEFAULT: '#D97706',
          hover: '#B45309',
          soft: '#FEF3C7',
        },
        crimson: {
          DEFAULT: '#C81E1E',
          soft: '#FEE2E2',
        },
        forest: {
          DEFAULT: '#166534',
          soft: '#DCFCE7',
        },
      },
      fontFamily: {
        display: ['"Bricolage Grotesque"', 'system-ui', 'sans-serif'],
        sans: ['"DM Sans"', 'system-ui', '-apple-system', 'sans-serif'],
      },
      borderRadius: {
        md: '6px',
        lg: '8px',
      },
    },
  },
  plugins: [],
};

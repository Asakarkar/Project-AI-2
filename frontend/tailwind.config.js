/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        forest: {
          50: "#eff5ed",
          100: "#dce9d8",
          200: "#bfd5b8",
          300: "#96b88d",
          400: "#6c9962",
          500: "#4b7c42",
          600: "#365f31",
          700: "#294b27",
          800: "#233d22",
          900: "#1d321d"
        },
        paper: "#f5f7f2",
        ink: "#1e2b21"
      },
      boxShadow: {
        soft: "0 12px 40px rgba(37, 57, 39, 0.06)"
      }
    }
  },
  plugins: []
};

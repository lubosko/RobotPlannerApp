import React from "react";
import ReactDOM from "react-dom/client";
import { CssBaseline, ThemeProvider, createTheme } from "@mui/material";
import "./i18n";
import "./style.css";
import App from "./App";
const theme = createTheme({
  palette: {
    primary: { main: "#126c67" },
    secondary: { main: "#e9a04f" },
    background: { default: "#f4f6f7", paper: "#fff" },
    text: { primary: "#18313b", secondary: "#667c85" },
  },
  typography: {
    fontFamily: "Inter, Segoe UI, Arial, sans-serif",
    h4: { fontWeight: 750, letterSpacing: "-0.04em" },
    h5: { fontWeight: 700, letterSpacing: "-0.02em" },
    button: { textTransform: "none", fontWeight: 650 },
  },
  shape: { borderRadius: 12 },
  components: {
    MuiButton: {
      defaultProps: { disableElevation: true },
      styleOverrides: { root: { minHeight: 44, paddingInline: 18 } },
    },
    MuiPaper: { styleOverrides: { root: { backgroundImage: "none" } } },
    MuiTextField: { defaultProps: { size: "small", fullWidth: true } },
    MuiChip: { styleOverrides: { root: { fontWeight: 650 } } },
  },
});
ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <App />
    </ThemeProvider>
  </React.StrictMode>,
);

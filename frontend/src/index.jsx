import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { Toaster } from "react-hot-toast";
import App from "./App";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <BrowserRouter>
      <App />
      {/* Global toast container — positioned top-right, dark theme */}
      <Toaster
        position="top-right"
        toastOptions={{
          duration: 4000,
          style: {
            background: "#1f2937",
            color: "#f3f4f6",
            border: "1px solid rgba(255,255,255,0.1)",
            borderRadius: "0.75rem",
          },
          success: { iconTheme: { primary: "#22c55e", secondary: "#f3f4f6" } },
          error: { iconTheme: { primary: "#ef4444", secondary: "#f3f4f6" } },
        }}
      />
    </BrowserRouter>
  </React.StrictMode>
);

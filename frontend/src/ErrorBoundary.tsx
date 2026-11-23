import { Component, type ReactNode } from 'react';

export class ErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    if (this.state.failed) return <main className="state-card" role="alert">
      <h1>Search is temporarily unavailable</h1>
      <p>Something went wrong displaying this page. Reload to try again.</p>
      <button className="secondary-button" onClick={() => window.location.reload()}>Reload page</button>
      <p><a href="/">Return to DeepSeekr home</a></p>
    </main>;
    return this.props.children;
  }
}

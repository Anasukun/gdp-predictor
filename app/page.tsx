import { loadDashboard } from './data';
import Dashboard from './dashboard';

export default function Page() {
  return <Dashboard data={loadDashboard()} />;
}

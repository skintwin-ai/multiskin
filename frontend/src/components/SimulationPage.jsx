import React, { useState, useEffect, useRef } from 'react';
import { motion } from 'framer-motion';
import { 
  Play, 
  Pause, 
  Square, 
  Settings, 
  Activity, 
  Zap, 
  Brain,
  Layers,
  TrendingUp,
  BarChart3,
  Gauge
} from 'lucide-react';
import * as d3 from 'd3';

// Interactive Simulation Controls Component
const SimulationControls = ({ onStart, onPause, onStop, onSettingsChange, isRunning }) => {
  const [settings, setSettings] = useState({
    timeStep: 0.01,
    duration: 1.0,
    gradientStrength: 0.8,
    agentActivity: 0.9
  });

  const handleSettingChange = (key, value) => {
    const newSettings = { ...settings, [key]: value };
    setSettings(newSettings);
    onSettingsChange(newSettings);
  };

  return (
    <div className="bg-card rounded-xl border border-border p-6">
      <h3 className="text-xl font-semibold mb-4 flex items-center space-x-2">
        <Settings className="w-5 h-5" />
        <span>Simulation Controls</span>
      </h3>
      
      {/* Control Buttons */}
      <div className="flex space-x-3 mb-6">
        <button
          onClick={onStart}
          disabled={isRunning}
          className="flex items-center space-x-2 bg-green-600 hover:bg-green-700 disabled:bg-gray-400 text-white px-4 py-2 rounded-lg transition-colors"
        >
          <Play className="w-4 h-4" />
          <span>Start</span>
        </button>
        
        <button
          onClick={onPause}
          disabled={!isRunning}
          className="flex items-center space-x-2 bg-yellow-600 hover:bg-yellow-700 disabled:bg-gray-400 text-white px-4 py-2 rounded-lg transition-colors"
        >
          <Pause className="w-4 h-4" />
          <span>Pause</span>
        </button>
        
        <button
          onClick={onStop}
          className="flex items-center space-x-2 bg-red-600 hover:bg-red-700 text-white px-4 py-2 rounded-lg transition-colors"
        >
          <Square className="w-4 h-4" />
          <span>Stop</span>
        </button>
      </div>

      {/* Settings */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div>
          <label className="block text-sm font-medium mb-2">Time Step (dt)</label>
          <input
            type="range"
            min="0.001"
            max="0.1"
            step="0.001"
            value={settings.timeStep}
            onChange={(e) => handleSettingChange('timeStep', parseFloat(e.target.value))}
            className="w-full"
          />
          <span className="text-sm text-muted-foreground">{settings.timeStep}</span>
        </div>
        
        <div>
          <label className="block text-sm font-medium mb-2">Duration (s)</label>
          <input
            type="range"
            min="0.1"
            max="10.0"
            step="0.1"
            value={settings.duration}
            onChange={(e) => handleSettingChange('duration', parseFloat(e.target.value))}
            className="w-full"
          />
          <span className="text-sm text-muted-foreground">{settings.duration}s</span>
        </div>
        
        <div>
          <label className="block text-sm font-medium mb-2">Gradient Strength</label>
          <input
            type="range"
            min="0.1"
            max="1.0"
            step="0.1"
            value={settings.gradientStrength}
            onChange={(e) => handleSettingChange('gradientStrength', parseFloat(e.target.value))}
            className="w-full"
          />
          <span className="text-sm text-muted-foreground">{settings.gradientStrength}</span>
        </div>
        
        <div>
          <label className="block text-sm font-medium mb-2">Agent Activity</label>
          <input
            type="range"
            min="0.1"
            max="1.0"
            step="0.1"
            value={settings.agentActivity}
            onChange={(e) => handleSettingChange('agentActivity', parseFloat(e.target.value))}
            className="w-full"
          />
          <span className="text-sm text-muted-foreground">{settings.agentActivity}</span>
        </div>
      </div>
    </div>
  );
};

// Real-time Metrics Display Component
const MetricsDisplay = ({ metrics }) => {
  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
      <div className="bg-card rounded-xl border border-border p-4">
        <div className="flex items-center space-x-2 mb-2">
          <Activity className="w-5 h-5 text-blue-600" />
          <span className="font-semibold">System Activity</span>
        </div>
        <div className="text-2xl font-bold text-blue-600">
          {metrics.systemActivity || 0}%
        </div>
        <div className="text-sm text-muted-foreground">
          Current processing load
        </div>
      </div>
      
      <div className="bg-card rounded-xl border border-border p-4">
        <div className="flex items-center space-x-2 mb-2">
          <Zap className="w-5 h-5 text-green-600" />
          <span className="font-semibold">Patterns Detected</span>
        </div>
        <div className="text-2xl font-bold text-green-600">
          {metrics.patternsDetected || 0}
        </div>
        <div className="text-sm text-muted-foreground">
          Emergent phenomena found
        </div>
      </div>
      
      <div className="bg-card rounded-xl border border-border p-4">
        <div className="flex items-center space-x-2 mb-2">
          <Brain className="w-5 h-5 text-purple-600" />
          <span className="font-semibold">Agent Insights</span>
        </div>
        <div className="text-2xl font-bold text-purple-600">
          {metrics.agentInsights || 0}
        </div>
        <div className="text-sm text-muted-foreground">
          Generated this session
        </div>
      </div>
    </div>
  );
};

// Interactive Network Visualization Component
const NetworkVisualization = ({ data, width = 600, height = 400 }) => {
  const svgRef = useRef();

  useEffect(() => {
    if (!data || !svgRef.current) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    // Create simulation data
    const nodes = [
      { id: "molecular", group: 1, x: width * 0.2, y: height * 0.8 },
      { id: "cellular", group: 2, x: width * 0.2, y: height * 0.5 },
      { id: "tissue", group: 3, x: width * 0.2, y: height * 0.2 },
      { id: "organ", group: 4, x: width * 0.2, y: height * 0.1 },
      { id: "atomspace", group: 5, x: width * 0.5, y: height * 0.5 },
      { id: "deep_tree_echo", group: 6, x: width * 0.8, y: height * 0.2 },
      { id: "marduk", group: 7, x: width * 0.8, y: height * 0.5 },
      { id: "ceo", group: 8, x: width * 0.8, y: height * 0.8 }
    ];

    const links = [
      { source: "molecular", target: "cellular" },
      { source: "cellular", target: "tissue" },
      { source: "tissue", target: "organ" },
      { source: "molecular", target: "atomspace" },
      { source: "cellular", target: "atomspace" },
      { source: "tissue", target: "atomspace" },
      { source: "organ", target: "atomspace" },
      { source: "atomspace", target: "deep_tree_echo" },
      { source: "atomspace", target: "marduk" },
      { source: "atomspace", target: "ceo" },
      { source: "deep_tree_echo", target: "marduk" },
      { source: "marduk", target: "ceo" }
    ];

    // Create force simulation
    const simulation = d3.forceSimulation(nodes)
      .force("link", d3.forceLink(links).id(d => d.id).distance(100))
      .force("charge", d3.forceManyBody().strength(-300))
      .force("center", d3.forceCenter(width / 2, height / 2));

    // Create links
    const link = svg.append("g")
      .selectAll("line")
      .data(links)
      .enter().append("line")
      .attr("stroke", "#999")
      .attr("stroke-opacity", 0.6)
      .attr("stroke-width", 2);

    // Create nodes
    const node = svg.append("g")
      .selectAll("circle")
      .data(nodes)
      .enter().append("circle")
      .attr("r", d => d.group === 5 ? 20 : 15)
      .attr("fill", d => {
        const colors = {
          1: "#3b82f6", 2: "#10b981", 3: "#f59e0b", 4: "#ef4444",
          5: "#8b5cf6", 6: "#06b6d4", 7: "#ec4899", 8: "#f97316"
        };
        return colors[d.group];
      })
      .call(d3.drag()
        .on("start", dragstarted)
        .on("drag", dragged)
        .on("end", dragended));

    // Add labels
    const labels = svg.append("g")
      .selectAll("text")
      .data(nodes)
      .enter().append("text")
      .text(d => d.id.replace("_", " "))
      .attr("font-size", "12px")
      .attr("text-anchor", "middle")
      .attr("dy", 4)
      .attr("fill", "white");

    // Update positions on simulation tick
    simulation.on("tick", () => {
      link
        .attr("x1", d => d.source.x)
        .attr("y1", d => d.source.y)
        .attr("x2", d => d.target.x)
        .attr("y2", d => d.target.y);

      node
        .attr("cx", d => d.x)
        .attr("cy", d => d.y);

      labels
        .attr("x", d => d.x)
        .attr("y", d => d.y);
    });

    function dragstarted(event, d) {
      if (!event.active) simulation.alphaTarget(0.3).restart();
      d.fx = d.x;
      d.fy = d.y;
    }

    function dragged(event, d) {
      d.fx = event.x;
      d.fy = event.y;
    }

    function dragended(event, d) {
      if (!event.active) simulation.alphaTarget(0);
      d.fx = null;
      d.fy = null;
    }

  }, [data, width, height]);

  return (
    <div className="bg-card rounded-xl border border-border p-6">
      <h3 className="text-xl font-semibold mb-4 flex items-center space-x-2">
        <Layers className="w-5 h-5" />
        <span>System Network</span>
      </h3>
      <svg
        ref={svgRef}
        width={width}
        height={height}
        className="w-full h-auto border border-border rounded-lg"
      />
    </div>
  );
};

// Main Simulation Page Component
const SimulationPage = () => {
  const [isRunning, setIsRunning] = useState(false);
  const [metrics, setMetrics] = useState({
    systemActivity: 0,
    patternsDetected: 0,
    agentInsights: 0
  });
  const [simulationData, setSimulationData] = useState(null);
  const [logs, setLogs] = useState([]);

  // Simulate real-time updates
  useEffect(() => {
    let interval;
    if (isRunning) {
      interval = setInterval(() => {
        setMetrics(prev => ({
          systemActivity: Math.min(100, prev.systemActivity + Math.random() * 10),
          patternsDetected: prev.patternsDetected + Math.floor(Math.random() * 3),
          agentInsights: prev.agentInsights + Math.floor(Math.random() * 2)
        }));

        // Add simulation logs
        const logMessages = [
          "Deep Tree Echo: Novel pattern detected in lipid organization",
          "Marduk: Tensor field stability analysis complete",
          "CEO: Coordinating agent communication",
          "System: Gradient coupling strength updated",
          "Atomspace: New emergent pattern registered"
        ];
        
        setLogs(prev => [
          ...prev.slice(-9),
          {
            timestamp: new Date().toLocaleTimeString(),
            message: logMessages[Math.floor(Math.random() * logMessages.length)]
          }
        ]);
      }, 1000);
    }
    return () => clearInterval(interval);
  }, [isRunning]);

  const handleStart = () => {
    setIsRunning(true);
    setLogs(prev => [...prev, {
      timestamp: new Date().toLocaleTimeString(),
      message: "Simulation started"
    }]);
  };

  const handlePause = () => {
    setIsRunning(false);
    setLogs(prev => [...prev, {
      timestamp: new Date().toLocaleTimeString(),
      message: "Simulation paused"
    }]);
  };

  const handleStop = () => {
    setIsRunning(false);
    setMetrics({ systemActivity: 0, patternsDetected: 0, agentInsights: 0 });
    setLogs([{
      timestamp: new Date().toLocaleTimeString(),
      message: "Simulation stopped and reset"
    }]);
  };

  const handleSettingsChange = (settings) => {
    console.log("Settings updated:", settings);
  };

  return (
    <div className="pt-20 min-h-screen">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
        >
          <h1 className="text-4xl md:text-5xl font-bold mb-6 text-center">
            Interactive <span className="bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">Simulation</span>
          </h1>
          
          <p className="text-xl text-muted-foreground text-center mb-12 max-w-3xl mx-auto">
            Experience the multiscale skin model in real-time with interactive controls and live visualizations
          </p>

          {/* Metrics Display */}
          <MetricsDisplay metrics={metrics} />

          {/* Main Content Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 mb-8">
            {/* Simulation Controls */}
            <SimulationControls
              onStart={handleStart}
              onPause={handlePause}
              onStop={handleStop}
              onSettingsChange={handleSettingsChange}
              isRunning={isRunning}
            />

            {/* Network Visualization */}
            <NetworkVisualization data={simulationData} />
          </div>

          {/* Simulation Logs */}
          <div className="bg-card rounded-xl border border-border p-6">
            <h3 className="text-xl font-semibold mb-4 flex items-center space-x-2">
              <BarChart3 className="w-5 h-5" />
              <span>Simulation Logs</span>
            </h3>
            <div className="bg-black rounded-lg p-4 h-64 overflow-y-auto font-mono text-sm">
              {logs.map((log, index) => (
                <div key={index} className="text-green-400 mb-1">
                  <span className="text-gray-500">[{log.timestamp}]</span> {log.message}
                </div>
              ))}
              {logs.length === 0 && (
                <div className="text-gray-500">Waiting for simulation to start...</div>
              )}
            </div>
          </div>
        </motion.div>
      </div>
    </div>
  );
};

export default SimulationPage;


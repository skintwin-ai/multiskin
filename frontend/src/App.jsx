import React, { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route, Link, useLocation } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import { 
  Brain, 
  Layers, 
  Microscope, 
  Network, 
  Zap, 
  BookOpen, 
  Code, 
  Play,
  ChevronRight,
  Github,
  Download,
  ExternalLink,
  Menu,
  X,
  Atom,
  Activity,
  Target,
  Sparkles
} from 'lucide-react';
import './App.css';

// Import components
import SimulationPage from './components/SimulationPage';
import DocumentationPage from './components/DocumentationPage';
import SourceCodePage from './components/SourceCodePage';

// Import assets
import systemArchitecture from './assets/system_architecture.png';
import cognitiveAgents from './assets/cognitive_agents_interaction.png';
import tensorFieldDynamics from './assets/tensor_field_dynamics.png';
import integrationWorkflow from './assets/integration_workflow.png';

// Navigation Component
const Navigation = () => {
  const [isOpen, setIsOpen] = useState(false);
  const location = useLocation();

  const navItems = [
    { path: '/', label: 'Home', icon: Brain },
    { path: '/architecture', label: 'Architecture', icon: Layers },
    { path: '/agents', label: 'Cognitive Agents', icon: Network },
    { path: '/simulation', label: 'Simulation', icon: Play },
    { path: '/documentation', label: 'Documentation', icon: BookOpen },
    { path: '/code', label: 'Source Code', icon: Code }
  ];

  return (
    <nav className="fixed top-0 left-0 right-0 z-50 bg-background/80 backdrop-blur-md border-b border-border">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex justify-between items-center h-16">
          <Link to="/" className="flex items-center space-x-2">
            <div className="w-8 h-8 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
              <Microscope className="w-5 h-5 text-white" />
            </div>
            <span className="font-bold text-xl bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">
              SkinTwin-ASI
            </span>
          </Link>

          {/* Desktop Navigation */}
          <div className="hidden md:flex items-center space-x-8">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = location.pathname === item.path;
              return (
                <Link
                  key={item.path}
                  to={item.path}
                  className={`flex items-center space-x-1 px-3 py-2 rounded-lg transition-all duration-200 ${
                    isActive 
                      ? 'bg-primary text-primary-foreground' 
                      : 'text-muted-foreground hover:text-foreground hover:bg-accent'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </div>

          {/* Mobile Menu Button */}
          <button
            onClick={() => setIsOpen(!isOpen)}
            className="md:hidden p-2 rounded-lg hover:bg-accent"
          >
            {isOpen ? <X className="w-6 h-6" /> : <Menu className="w-6 h-6" />}
          </button>
        </div>

        {/* Mobile Navigation */}
        <AnimatePresence>
          {isOpen && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              className="md:hidden border-t border-border"
            >
              <div className="py-4 space-y-2">
                {navItems.map((item) => {
                  const Icon = item.icon;
                  const isActive = location.pathname === item.path;
                  return (
                    <Link
                      key={item.path}
                      to={item.path}
                      onClick={() => setIsOpen(false)}
                      className={`flex items-center space-x-2 px-4 py-3 rounded-lg transition-all duration-200 ${
                        isActive 
                          ? 'bg-primary text-primary-foreground' 
                          : 'text-muted-foreground hover:text-foreground hover:bg-accent'
                      }`}
                    >
                      <Icon className="w-5 h-5" />
                      <span>{item.label}</span>
                    </Link>
                  );
                })}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </nav>
  );
};

// Hero Section Component
const HeroSection = () => {
  return (
    <section className="relative min-h-screen flex items-center justify-center overflow-hidden">
      {/* Animated Background */}
      <div className="absolute inset-0 bg-gradient-to-br from-blue-50 via-purple-50 to-pink-50 dark:from-blue-950/20 dark:via-purple-950/20 dark:to-pink-950/20">
        <div className="absolute inset-0 bg-grid-pattern opacity-5"></div>
      </div>

      {/* Floating Elements */}
      <div className="absolute inset-0 overflow-hidden">
        {[...Array(20)].map((_, i) => (
          <motion.div
            key={i}
            className="absolute w-2 h-2 bg-blue-400/30 rounded-full"
            animate={{
              x: [0, 100, 0],
              y: [0, -100, 0],
              opacity: [0.3, 0.8, 0.3],
            }}
            transition={{
              duration: 10 + i * 2,
              repeat: Infinity,
              ease: "easeInOut",
            }}
            style={{
              left: `${Math.random() * 100}%`,
              top: `${Math.random() * 100}%`,
            }}
          />
        ))}
      </div>

      <div className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 text-center">
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8 }}
        >
          <h1 className="text-4xl md:text-6xl lg:text-7xl font-bold mb-6">
            <span className="bg-gradient-to-r from-blue-600 via-purple-600 to-pink-600 bg-clip-text text-transparent">
              Multiscale Skin Model
            </span>
            <br />
            <span className="text-foreground">OpenCog Integration</span>
          </h1>
          
          <p className="text-xl md:text-2xl text-muted-foreground mb-8 max-w-4xl mx-auto leading-relaxed">
            A revolutionary cognitive architecture that models skin biology across molecular, 
            cellular, tissue, and organ scales using distributed AI agents and tensor field mathematics.
          </p>

          <div className="flex flex-col sm:flex-row gap-4 justify-center items-center mb-12">
            <Link
              to="/simulation"
              className="group bg-gradient-to-r from-blue-600 to-purple-600 text-white px-8 py-4 rounded-xl font-semibold text-lg hover:shadow-lg hover:shadow-blue-500/25 transition-all duration-300 flex items-center space-x-2"
            >
              <Play className="w-5 h-5" />
              <span>Try Simulation</span>
              <ChevronRight className="w-5 h-5 group-hover:translate-x-1 transition-transform" />
            </Link>
            
            <Link
              to="/documentation"
              className="border border-border px-8 py-4 rounded-xl font-semibold text-lg hover:bg-accent transition-all duration-300 flex items-center space-x-2"
            >
              <BookOpen className="w-5 h-5" />
              <span>Documentation</span>
            </Link>
          </div>

          {/* Key Features */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 max-w-4xl mx-auto">
            {[
              {
                icon: Layers,
                title: "Multiscale Modeling",
                description: "From molecular to organ-level biological processes"
              },
              {
                icon: Brain,
                title: "Cognitive AI Agents",
                description: "Deep Tree Echo, Marduk, and CEO working together"
              },
              {
                icon: Zap,
                title: "Real-time Analysis",
                description: "Emergent phenomena detection and pattern recognition"
              }
            ].map((feature, index) => (
              <motion.div
                key={index}
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.6, delay: 0.2 + index * 0.1 }}
                className="bg-card/50 backdrop-blur-sm border border-border rounded-xl p-6 hover:shadow-lg transition-all duration-300"
              >
                <feature.icon className="w-8 h-8 text-blue-600 mb-4 mx-auto" />
                <h3 className="font-semibold text-lg mb-2">{feature.title}</h3>
                <p className="text-muted-foreground">{feature.description}</p>
              </motion.div>
            ))}
          </div>
        </motion.div>
      </div>
    </section>
  );
};

// Architecture Page Component
const ArchitecturePage = () => {
  return (
    <div className="pt-20 min-h-screen">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
        >
          <h1 className="text-4xl md:text-5xl font-bold mb-6 text-center">
            System <span className="bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">Architecture</span>
          </h1>
          
          <p className="text-xl text-muted-foreground text-center mb-12 max-w-3xl mx-auto">
            Explore the layered architecture that bridges biological modeling with cognitive reasoning
          </p>

          {/* Architecture Diagram */}
          <div className="mb-12">
            <div className="bg-card rounded-xl border border-border p-6 hover:shadow-lg transition-all duration-300">
              <img 
                src={systemArchitecture} 
                alt="System Architecture" 
                className="w-full h-auto rounded-lg"
              />
            </div>
          </div>

          {/* Architecture Layers */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 mb-12">
            {[
              {
                title: "Biological Modeling Layer",
                icon: Microscope,
                description: "Core multiscale skin model components including tensor fields, gradient dynamics, and cross-scale coupling mechanisms.",
                features: ["Tensor Field Model", "Gradient Dynamics", "Cross-Scale Coupling", "Scale Mappings"]
              },
              {
                title: "Integration Layer",
                icon: Network,
                description: "Bridge between biological models and cognitive architecture through atomspace mapping and pattern recognition.",
                features: ["Atomspace Bridge", "Pattern Recognition", "Emergent Observer", "Cognitive Interface"]
              },
              {
                title: "Cognitive Processing Layer",
                icon: Brain,
                description: "Distributed agent network with specialized agents for different aspects of biological analysis.",
                features: ["Deep Tree Echo", "Marduk Agent", "CEO Coordination", "Agent Communication"]
              },
              {
                title: "Interface Layer",
                icon: Target,
                description: "APIs, visualization tools, and user interaction mechanisms for system exploration and analysis.",
                features: ["REST APIs", "Interactive Visualizations", "User Interface", "Real-time Updates"]
              }
            ].map((layer, index) => (
              <motion.div
                key={index}
                initial={{ opacity: 0, x: index % 2 === 0 ? -20 : 20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ duration: 0.6, delay: index * 0.1 }}
                className="bg-card rounded-xl border border-border p-6 hover:shadow-lg transition-all duration-300"
              >
                <div className="flex items-center space-x-3 mb-4">
                  <div className="w-10 h-10 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
                    <layer.icon className="w-6 h-6 text-white" />
                  </div>
                  <h3 className="text-xl font-semibold">{layer.title}</h3>
                </div>
                <p className="text-muted-foreground mb-4">{layer.description}</p>
                <ul className="space-y-2">
                  {layer.features.map((feature, featureIndex) => (
                    <li key={featureIndex} className="flex items-center space-x-2">
                      <ChevronRight className="w-4 h-4 text-blue-600" />
                      <span className="text-sm">{feature}</span>
                    </li>
                  ))}
                </ul>
              </motion.div>
            ))}
          </div>

          {/* Integration Workflow */}
          <div className="bg-card rounded-xl border border-border p-6">
            <h2 className="text-2xl font-semibold mb-6 text-center">Integration Workflow</h2>
            <img 
              src={integrationWorkflow} 
              alt="Integration Workflow" 
              className="w-full h-auto rounded-lg"
            />
          </div>
        </motion.div>
      </div>
    </div>
  );
};

// Cognitive Agents Page Component
const CognitiveAgentsPage = () => {
  const agents = [
    {
      name: "Deep Tree Echo",
      role: "Novelty Detection & Exploration",
      color: "from-cyan-500 to-blue-600",
      icon: Sparkles,
      description: "Specializes in discovering unexpected patterns, identifying fundamental biological components, and exploring possibility spaces.",
      capabilities: [
        "Prime factor analysis of biological processes",
        "Novelty detection in multiscale data",
        "Possibility space exploration",
        "Insight generation and discovery"
      ]
    },
    {
      name: "Marduk",
      role: "Structured Analysis & Logic",
      color: "from-purple-500 to-pink-600",
      icon: Atom,
      description: "Focuses on rigorous mathematical representations, system stability analysis, and categorical logic applications.",
      capabilities: [
        "Metric tensor analysis",
        "Orthoplex representation modeling",
        "Categorical logic frameworks",
        "Blueprint generation for interventions"
      ]
    },
    {
      name: "CEO",
      role: "Coordination & Neural Computation",
      color: "from-yellow-500 to-orange-600",
      icon: Activity,
      description: "Coordinates agent activities while providing neural computation through JAX-based machine learning systems.",
      capabilities: [
        "Resource allocation and management",
        "System coherence maintenance",
        "Neural pattern recognition",
        "Agent communication facilitation"
      ]
    }
  ];

  return (
    <div className="pt-20 min-h-screen">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
        >
          <h1 className="text-4xl md:text-5xl font-bold mb-6 text-center">
            Cognitive <span className="bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">Agents</span>
          </h1>
          
          <p className="text-xl text-muted-foreground text-center mb-12 max-w-3xl mx-auto">
            Meet the distributed AI agents that collaborate to analyze complex biological systems
          </p>

          {/* Agent Interaction Visualization */}
          <div className="mb-12">
            <div className="bg-card rounded-xl border border-border p-6 hover:shadow-lg transition-all duration-300">
              <img 
                src={cognitiveAgents} 
                alt="Cognitive Agents Interaction" 
                className="w-full h-auto rounded-lg"
              />
            </div>
          </div>

          {/* Agent Cards */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8 mb-12">
            {agents.map((agent, index) => (
              <motion.div
                key={index}
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.6, delay: index * 0.2 }}
                className="bg-card rounded-xl border border-border p-6 hover:shadow-lg transition-all duration-300"
              >
                <div className="flex items-center space-x-3 mb-4">
                  <div className={`w-12 h-12 bg-gradient-to-br ${agent.color} rounded-lg flex items-center justify-center`}>
                    <agent.icon className="w-7 h-7 text-white" />
                  </div>
                  <div>
                    <h3 className="text-xl font-semibold">{agent.name}</h3>
                    <p className="text-sm text-muted-foreground">{agent.role}</p>
                  </div>
                </div>
                
                <p className="text-muted-foreground mb-4">{agent.description}</p>
                
                <div className="space-y-2">
                  <h4 className="font-semibold text-sm">Key Capabilities:</h4>
                  <ul className="space-y-1">
                    {agent.capabilities.map((capability, capIndex) => (
                      <li key={capIndex} className="flex items-start space-x-2">
                        <ChevronRight className="w-4 h-4 text-blue-600 mt-0.5 flex-shrink-0" />
                        <span className="text-sm">{capability}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </motion.div>
            ))}
          </div>

          {/* Collaboration Framework */}
          <div className="bg-card rounded-xl border border-border p-8">
            <h2 className="text-2xl font-semibold mb-6 text-center">Agent Collaboration Framework</h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
              <div>
                <h3 className="text-lg font-semibold mb-4">Communication Patterns</h3>
                <ul className="space-y-3">
                  <li className="flex items-center space-x-3">
                    <div className="w-3 h-3 bg-cyan-500 rounded-full"></div>
                    <span>Deep Tree Echo → Marduk: Novel pattern insights</span>
                  </li>
                  <li className="flex items-center space-x-3">
                    <div className="w-3 h-3 bg-purple-500 rounded-full"></div>
                    <span>Marduk → CEO: Structured analysis results</span>
                  </li>
                  <li className="flex items-center space-x-3">
                    <div className="w-3 h-3 bg-orange-500 rounded-full"></div>
                    <span>CEO → All: Coordination and resource allocation</span>
                  </li>
                </ul>
              </div>
              <div>
                <h3 className="text-lg font-semibold mb-4">Collaborative Outcomes</h3>
                <ul className="space-y-3">
                  <li className="flex items-center space-x-3">
                    <Sparkles className="w-4 h-4 text-blue-600" />
                    <span>Emergent phenomena detection</span>
                  </li>
                  <li className="flex items-center space-x-3">
                    <Atom className="w-4 h-4 text-purple-600" />
                    <span>Quantitative biological insights</span>
                  </li>
                  <li className="flex items-center space-x-3">
                    <Activity className="w-4 h-4 text-orange-600" />
                    <span>Coordinated system responses</span>
                  </li>
                </ul>
              </div>
            </div>
          </div>
        </motion.div>
      </div>
    </div>
  );
};

// Main App Component
const App = () => {
  return (
    <Router>
      <div className="min-h-screen bg-background text-foreground">
        <Navigation />
        
        <Routes>
          <Route path="/" element={<HeroSection />} />
          <Route path="/architecture" element={<ArchitecturePage />} />
          <Route path="/agents" element={<CognitiveAgentsPage />} />
          <Route path="/simulation" element={<SimulationPage />} />
          <Route path="/documentation" element={<DocumentationPage />} />
          <Route path="/code" element={<SourceCodePage />} />
        </Routes>
      </div>
    </Router>
  );
};

export default App;


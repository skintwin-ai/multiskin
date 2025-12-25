import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { 
  BookOpen, 
  Code, 
  Layers, 
  Brain, 
  Zap, 
  Settings,
  ChevronRight,
  ChevronDown,
  FileText,
  Download,
  ExternalLink,
  Search,
  Filter,
  Tag
} from 'lucide-react';

// Documentation Section Component
const DocSection = ({ title, icon: Icon, children, defaultOpen = false }) => {
  const [isOpen, setIsOpen] = useState(defaultOpen);

  return (
    <div className="border border-border rounded-lg mb-4">
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="w-full flex items-center justify-between p-4 text-left hover:bg-muted/50 transition-colors"
      >
        <div className="flex items-center space-x-3">
          <Icon className="w-5 h-5 text-primary" />
          <span className="font-semibold text-lg">{title}</span>
        </div>
        {isOpen ? <ChevronDown className="w-5 h-5" /> : <ChevronRight className="w-5 h-5" />}
      </button>
      
      {isOpen && (
        <motion.div
          initial={{ opacity: 0, height: 0 }}
          animate={{ opacity: 1, height: 'auto' }}
          exit={{ opacity: 0, height: 0 }}
          className="border-t border-border p-6"
        >
          {children}
        </motion.div>
      )}
    </div>
  );
};

// Code Block Component
const CodeBlock = ({ language, children }) => {
  return (
    <div className="bg-black rounded-lg p-4 my-4 overflow-x-auto">
      <div className="flex items-center justify-between mb-2">
        <span className="text-sm text-gray-400">{language}</span>
        <button className="text-gray-400 hover:text-white text-sm">Copy</button>
      </div>
      <pre className="text-green-400 text-sm">
        <code>{children}</code>
      </pre>
    </div>
  );
};

// API Reference Component
const APIReference = () => {
  const endpoints = [
    {
      method: 'POST',
      path: '/api/skin/system/create',
      description: 'Create a new multiscale skin system instance',
      response: '{ "success": true, "system_id": "uuid" }'
    },
    {
      method: 'POST',
      path: '/api/skin/system/start',
      description: 'Start the multiscale skin system',
      response: '{ "success": true, "result": {...} }'
    },
    {
      method: 'GET',
      path: '/api/skin/system/status',
      description: 'Get current system status',
      response: '{ "success": true, "status": {...} }'
    },
    {
      method: 'POST',
      path: '/api/skin/simulation/step',
      description: 'Run a single simulation step',
      parameters: '{ "dt": 0.01 }',
      response: '{ "success": true, "result": {...} }'
    },
    {
      method: 'GET',
      path: '/api/skin/agents/status',
      description: 'Get status of all cognitive agents',
      response: '{ "success": true, "agents": {...} }'
    },
    {
      method: 'GET',
      path: '/api/skin/gradients/status',
      description: 'Get current gradient field status',
      response: '{ "success": true, "gradients": {...} }'
    }
  ];

  return (
    <div className="space-y-4">
      {endpoints.map((endpoint, index) => (
        <div key={index} className="border border-border rounded-lg p-4">
          <div className="flex items-center space-x-3 mb-2">
            <span className={`px-2 py-1 rounded text-xs font-mono ${
              endpoint.method === 'GET' ? 'bg-green-100 text-green-800' : 'bg-blue-100 text-blue-800'
            }`}>
              {endpoint.method}
            </span>
            <code className="text-sm font-mono">{endpoint.path}</code>
          </div>
          <p className="text-muted-foreground mb-3">{endpoint.description}</p>
          
          {endpoint.parameters && (
            <div className="mb-3">
              <h4 className="font-semibold mb-1">Parameters:</h4>
              <CodeBlock language="json">{endpoint.parameters}</CodeBlock>
            </div>
          )}
          
          <div>
            <h4 className="font-semibold mb-1">Response:</h4>
            <CodeBlock language="json">{endpoint.response}</CodeBlock>
          </div>
        </div>
      ))}
    </div>
  );
};

// Installation Guide Component
const InstallationGuide = () => {
  return (
    <div className="space-y-6">
      <div>
        <h3 className="text-xl font-semibold mb-3">Prerequisites</h3>
        <ul className="list-disc list-inside space-y-2 text-muted-foreground">
          <li>Python 3.11 or higher</li>
          <li>Node.js 20.x or higher</li>
          <li>JAX and JAXlib for neural computation</li>
          <li>Flask for backend API</li>
          <li>React for frontend interface</li>
        </ul>
      </div>

      <div>
        <h3 className="text-xl font-semibold mb-3">Backend Setup</h3>
        <CodeBlock language="bash">{`# Clone the repository
git clone https://github.com/your-org/multiscale-skin-opencog.git
cd multiscale-skin-opencog

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt

# Start the Flask API
cd multiscale-skin-api
python src/main.py`}</CodeBlock>
      </div>

      <div>
        <h3 className="text-xl font-semibold mb-3">Frontend Setup</h3>
        <CodeBlock language="bash">{`# Navigate to frontend directory
cd multiscale-skin-website

# Install dependencies
pnpm install

# Start development server
pnpm run dev`}</CodeBlock>
      </div>

      <div>
        <h3 className="text-xl font-semibold mb-3">Docker Setup (Alternative)</h3>
        <CodeBlock language="bash">{`# Build and run with Docker Compose
docker-compose up --build

# Access the application
# Frontend: http://localhost:3000
# Backend API: http://localhost:5000`}</CodeBlock>
      </div>
    </div>
  );
};

// Usage Examples Component
const UsageExamples = () => {
  return (
    <div className="space-y-6">
      <div>
        <h3 className="text-xl font-semibold mb-3">Basic System Initialization</h3>
        <CodeBlock language="python">{`from src.main_integration import create_multiscale_skin_system

# Create system instance
system = create_multiscale_skin_system()

# Start the system
result = system.start_system()
print(f"System started: {result}")

# Run simulation step
step_result = system.simulate_step(dt=0.01)
print(f"Simulation step: {step_result}")

# Get system status
status = system.get_system_status()
print(f"System status: {status}")`}</CodeBlock>
      </div>

      <div>
        <h3 className="text-xl font-semibold mb-3">Cognitive Agent Interaction</h3>
        <CodeBlock language="python">{`from src.cognitive_agents import AgentType, CognitiveAgentSystem

# Initialize agent system
agent_system = CognitiveAgentSystem()

# Get agent insights
deep_tree_insights = agent_system.get_agent_insights(AgentType.DEEP_TREE_ECHO)
marduk_analysis = agent_system.get_agent_insights(AgentType.MARDUK)
ceo_coordination = agent_system.get_agent_insights(AgentType.CEO)

print(f"Deep Tree Echo: {deep_tree_insights}")
print(f"Marduk: {marduk_analysis}")
print(f"CEO: {ceo_coordination}")`}</CodeBlock>
      </div>

      <div>
        <h3 className="text-xl font-semibold mb-3">Tensor Field Analysis</h3>
        <CodeBlock language="python">{`from src.tensor_field import TensorFieldModel, ScaleLevel
from src.gradient_dynamics import GradientDynamicsSystem

# Create tensor field model
tensor_model = TensorFieldModel()

# Initialize gradient system
gradient_system = GradientDynamicsSystem()

# Analyze pH gradient
ph_field = tensor_model.get_field_at_scale(ScaleLevel.TISSUE, "ph")
ph_gradient = gradient_system.compute_gradient(ph_field)

print(f"pH gradient strength: {ph_gradient.magnitude}")
print(f"pH gradient direction: {ph_gradient.direction}")`}</CodeBlock>
      </div>

      <div>
        <h3 className="text-xl font-semibold mb-3">REST API Usage</h3>
        <CodeBlock language="javascript">{`// Create system instance
const createResponse = await fetch('/api/skin/system/create', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' }
});

// Start simulation
const startResponse = await fetch('/api/skin/system/start', {
  method: 'POST'
});

// Run simulation step
const stepResponse = await fetch('/api/skin/simulation/step', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ dt: 0.01 })
});

// Get agent status
const agentsResponse = await fetch('/api/skin/agents/status');
const agentsData = await agentsResponse.json();
console.log('Agent status:', agentsData);`}</CodeBlock>
      </div>
    </div>
  );
};

// Main Documentation Page Component
const DocumentationPage = () => {
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('all');

  const categories = [
    { id: 'all', name: 'All Documentation', icon: BookOpen },
    { id: 'api', name: 'API Reference', icon: Code },
    { id: 'installation', name: 'Installation', icon: Settings },
    { id: 'usage', name: 'Usage Examples', icon: Zap },
    { id: 'architecture', name: 'Architecture', icon: Layers },
    { id: 'agents', name: 'Cognitive Agents', icon: Brain }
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
            <span className="bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">Documentation</span>
          </h1>
          
          <p className="text-xl text-muted-foreground text-center mb-12 max-w-3xl mx-auto">
            Comprehensive guides, API references, and examples for the multiscale skin model integration
          </p>

          {/* Search and Filter */}
          <div className="flex flex-col md:flex-row gap-4 mb-8">
            <div className="relative flex-1">
              <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-muted-foreground w-4 h-4" />
              <input
                type="text"
                placeholder="Search documentation..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="w-full pl-10 pr-4 py-2 border border-border rounded-lg bg-background focus:outline-none focus:ring-2 focus:ring-primary"
              />
            </div>
            
            <div className="flex gap-2 flex-wrap">
              {categories.map((category) => {
                const Icon = category.icon;
                return (
                  <button
                    key={category.id}
                    onClick={() => setSelectedCategory(category.id)}
                    className={`flex items-center space-x-2 px-3 py-2 rounded-lg text-sm transition-colors ${
                      selectedCategory === category.id
                        ? 'bg-primary text-primary-foreground'
                        : 'bg-muted hover:bg-muted/80'
                    }`}
                  >
                    <Icon className="w-4 h-4" />
                    <span>{category.name}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Documentation Sections */}
          <div className="space-y-6">
            <DocSection title="Getting Started" icon={BookOpen} defaultOpen={true}>
              <div className="prose prose-gray max-w-none">
                <p className="text-lg mb-4">
                  The Multiscale Skin Model with OpenCog Integration represents a groundbreaking approach to 
                  biological modeling that combines quantitative multiscale physics with qualitative cognitive reasoning.
                </p>
                
                <h3 className="text-xl font-semibold mb-3">Key Features</h3>
                <ul className="list-disc list-inside space-y-2 mb-6">
                  <li>Multiscale tensor field modeling across molecular, cellular, tissue, and organ scales</li>
                  <li>Distributed cognitive agents for intelligent analysis and pattern recognition</li>
                  <li>Real-time gradient dynamics simulation with pH, water activity, and lipid concentration</li>
                  <li>Emergent phenomena detection and analysis</li>
                  <li>OpenCog atomspace integration for symbolic reasoning</li>
                  <li>JAX-based neural computation for the CEO subsystem</li>
                </ul>

                <h3 className="text-xl font-semibold mb-3">System Architecture</h3>
                <p className="mb-4">
                  The system consists of four main layers:
                </p>
                <ul className="list-disc list-inside space-y-2">
                  <li><strong>Biological Modeling Layer:</strong> Core multiscale skin model with tensor fields and gradient dynamics</li>
                  <li><strong>Integration Layer:</strong> Bridge between biological models and cognitive architecture</li>
                  <li><strong>Cognitive Layer:</strong> Distributed AI agents (Deep Tree Echo, Marduk, CEO) for analysis</li>
                  <li><strong>Interface Layer:</strong> Web-based visualization and interaction system</li>
                </ul>
              </div>
            </DocSection>

            <DocSection title="Installation Guide" icon={Settings}>
              <InstallationGuide />
            </DocSection>

            <DocSection title="API Reference" icon={Code}>
              <APIReference />
            </DocSection>

            <DocSection title="Usage Examples" icon={Zap}>
              <UsageExamples />
            </DocSection>

            <DocSection title="Cognitive Agents" icon={Brain}>
              <div className="space-y-6">
                <div>
                  <h3 className="text-xl font-semibold mb-3">Deep Tree Echo</h3>
                  <p className="text-muted-foreground mb-4">
                    Specializes in novelty detection and exploration, aligned with primes and the pure simplex of the system.
                  </p>
                  <ul className="list-disc list-inside space-y-1 text-muted-foreground">
                    <li>Prime factor analysis of biological processes</li>
                    <li>Novelty detection in multiscale data</li>
                    <li>Possibility space exploration</li>
                    <li>Insight generation and discovery</li>
                  </ul>
                </div>

                <div>
                  <h3 className="text-xl font-semibold mb-3">Marduk</h3>
                  <p className="text-muted-foreground mb-4">
                    Brings the metric tensor and orthoplex representation, casting raw essence into categorical logic.
                  </p>
                  <ul className="list-disc list-inside space-y-1 text-muted-foreground">
                    <li>Metric tensor analysis</li>
                    <li>Orthoplex representation modeling</li>
                    <li>Categorical logic frameworks</li>
                    <li>Blueprint generation for interventions</li>
                  </ul>
                </div>

                <div>
                  <h3 className="text-xl font-semibold mb-3">CEO (JAX-based)</h3>
                  <p className="text-muted-foreground mb-4">
                    Cognitive Execution Orchestration system using JAX for neural computation and agent coordination.
                  </p>
                  <ul className="list-disc list-inside space-y-1 text-muted-foreground">
                    <li>Resource allocation and management</li>
                    <li>System coherence maintenance</li>
                    <li>Neural pattern recognition</li>
                    <li>Agent communication facilitation</li>
                  </ul>
                </div>
              </div>
            </DocSection>

            <DocSection title="Mathematical Framework" icon={Layers}>
              <div className="space-y-6">
                <div>
                  <h3 className="text-xl font-semibold mb-3">Tensor Field Equations</h3>
                  <p className="text-muted-foreground mb-4">
                    The core mathematical framework uses tensor fields to represent biological quantities across scales.
                  </p>
                  <CodeBlock language="latex">{`∂T/∂t + ∇·(vT) = D∇²T + S(T) + C(T,s)

Where:
- T: Tensor field (pH, water activity, lipid concentration)
- v: Velocity field
- D: Diffusion tensor
- S(T): Source/sink terms
- C(T,s): Cross-scale coupling terms`}</CodeBlock>
                </div>

                <div>
                  <h3 className="text-xl font-semibold mb-3">Cross-Scale Coupling</h3>
                  <p className="text-muted-foreground mb-4">
                    Coupling operators connect different spatial and temporal scales.
                  </p>
                  <CodeBlock language="latex">{`Ψ(s₁→s₂) = ∫ K(x,x',s₁,s₂) T(x',s₁) dx'

Where:
- Ψ: Cross-scale coupling operator
- K: Coupling kernel
- s₁, s₂: Source and target scales
- T: Field at source scale`}</CodeBlock>
                </div>

                <div>
                  <h3 className="text-xl font-semibold mb-3">Gradient Dynamics</h3>
                  <p className="text-muted-foreground mb-4">
                    Gradient fields drive biological processes and emergent phenomena.
                  </p>
                  <CodeBlock language="latex">{`∇φ = (∂φ/∂x, ∂φ/∂y, ∂φ/∂z)

Gradient coupling strength:
G = |∇φ₁ × ∇φ₂| / (|∇φ₁| |∇φ₂|)`}</CodeBlock>
                </div>
              </div>
            </DocSection>
          </div>

          {/* Download Resources */}
          <div className="mt-12 bg-card rounded-xl border border-border p-6">
            <h3 className="text-xl font-semibold mb-4 flex items-center space-x-2">
              <Download className="w-5 h-5" />
              <span>Download Resources</span>
            </h3>
            
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <a
                href="#"
                className="flex items-center space-x-3 p-4 border border-border rounded-lg hover:bg-muted/50 transition-colors"
              >
                <FileText className="w-8 h-8 text-blue-600" />
                <div>
                  <div className="font-semibold">Technical Paper</div>
                  <div className="text-sm text-muted-foreground">Complete research paper (PDF)</div>
                </div>
                <ExternalLink className="w-4 h-4 ml-auto" />
              </a>
              
              <a
                href="#"
                className="flex items-center space-x-3 p-4 border border-border rounded-lg hover:bg-muted/50 transition-colors"
              >
                <Code className="w-8 h-8 text-green-600" />
                <div>
                  <div className="font-semibold">Source Code</div>
                  <div className="text-sm text-muted-foreground">GitHub repository</div>
                </div>
                <ExternalLink className="w-4 h-4 ml-auto" />
              </a>
              
              <a
                href="#"
                className="flex items-center space-x-3 p-4 border border-border rounded-lg hover:bg-muted/50 transition-colors"
              >
                <Layers className="w-8 h-8 text-purple-600" />
                <div>
                  <div className="font-semibold">Datasets</div>
                  <div className="text-sm text-muted-foreground">Sample data and models</div>
                </div>
                <ExternalLink className="w-4 h-4 ml-auto" />
              </a>
            </div>
          </div>
        </motion.div>
      </div>
    </div>
  );
};

export default DocumentationPage;


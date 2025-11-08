"""
Deep Q-Network (DQN) Agent for Trading
Extensive implementation with:
- Deep neural network for Q-value estimation
- Experience replay buffer
- Target network for stable learning
- Epsilon-greedy exploration with decay
- Checkpointing and model persistence
- Proper evaluation metrics
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque, namedtuple
from typing import Dict, Tuple, List, Optional
from enum import Enum
from pathlib import Path
import json

from core.config import RANDOM_SEED, get_model_path
from core.utils import setup_logger

logger = setup_logger(__name__, "dqn_agent.log")

# Set random seeds for reproducibility
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


class Action(Enum):
    """Trading actions"""
    LONG = 0
    SHORT = 1
    HOLD = 2


# Experience tuple for replay buffer
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Experience Replay Buffer for DQN
    Stores past experiences and samples random batches for training
    """
    
    def __init__(self, capacity: int = 10000):
        """
        Initialize replay buffer
        
        Args:
            capacity: Maximum number of experiences to store
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        logger.info(f"ReplayBuffer initialized with capacity: {capacity}")
    
    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """
        Add experience to buffer
        
        Args:
            state: Current state (features)
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        self.buffer.append(Experience(state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> List[Experience]:
        """
        Sample random batch of experiences
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            List of experiences
        """
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[idx] for idx in indices]
    
    def __len__(self) -> int:
        """Get current size of buffer"""
        return len(self.buffer)


class QNetwork(nn.Module):
    """
    Deep Q-Network: Neural network for estimating Q-values
    Architecture: Input -> Hidden Layers with Dropout + LayerNorm -> Output (3 actions)
    Uses LayerNorm instead of BatchNorm to handle batch size = 1
    """
    
    def __init__(self, state_size: int, action_size: int, hidden_sizes: List[int] = [256, 128, 64]):
        """
        Initialize Q-Network
        
        Args:
            state_size: Dimension of state (number of features)
            action_size: Number of possible actions
            hidden_sizes: List of hidden layer sizes
        """
        super(QNetwork, self).__init__()
        
        self.state_size = state_size
        self.action_size = action_size
        
        # Build network layers
        layers = []
        prev_size = state_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))  # Dropout for regularization
            layers.append(nn.LayerNorm(hidden_size))  # Layer normalization (works with batch size = 1)
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, action_size))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self.apply(self._init_weights)
        
        logger.info(f"QNetwork initialized: {state_size} -> {hidden_sizes} -> {action_size}")
    
    def _init_weights(self, module):
        """Initialize network weights using Xavier initialization"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through network
        
        Args:
            state: State tensor
            
        Returns:
            Q-values for each action
        """
        return self.network(state)


class DQNTradingAgent:
    """
    Extensive DQN Trading Agent
    Uses deep reinforcement learning to learn optimal trading policies
    """
    
    def __init__(
        self,
        n_features: int,
        learning_rate: float = 0.001,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 10000,
        batch_size: int = 64,
        target_update_freq: int = 10,
        hidden_sizes: List[int] = [256, 128, 64]
    ):
        """
        Initialize DQN Agent
        
        Args:
            n_features: Number of input features
            learning_rate: Learning rate for optimizer
            gamma: Discount factor for future rewards
            epsilon_start: Initial exploration rate
            epsilon_end: Minimum exploration rate
            epsilon_decay: Epsilon decay rate per episode
            buffer_size: Replay buffer capacity
            batch_size: Batch size for training
            target_update_freq: Frequency to update target network
            hidden_sizes: Hidden layer sizes
        """
        self.n_features = n_features
        self.n_actions = len(Action)
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Device configuration (GPU support)
        # Priority: CUDA GPU > Apple Silicon MPS > CPU
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            logger.info(f"Using device: CUDA GPU ({torch.cuda.get_device_name(0)})")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device("mps")
            logger.info(f"Using device: Apple Silicon GPU (MPS)")
        else:
            self.device = torch.device("cpu")
            logger.info(f"Using device: CPU")
        
        # Check config override
        try:
            import config_api
            if hasattr(config_api, 'FORCE_CPU') and config_api.FORCE_CPU:
                self.device = torch.device("cpu")
                logger.info(f"Device overridden to CPU (config_api.FORCE_CPU=True)")
        except ImportError:
            pass
        
        # Q-Networks
        self.policy_net = QNetwork(n_features, self.n_actions, hidden_sizes).to(self.device)
        self.target_net = QNetwork(n_features, self.n_actions, hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target network in eval mode
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Training metrics
        self.episode = 0
        self.training_history = {
            'episodes': [],
            'losses': [],
            'rewards': [],
            'epsilon': [],
            'q_values': []
        }
        
        # Performance tracking
        self.cumulative_reward = 0
        self.episode_rewards = []
        
        logger.info(f"DQNTradingAgent initialized with {n_features} features")
        logger.info(f"Network architecture: {n_features} -> {hidden_sizes} -> {self.n_actions}")
        logger.info(f"Hyperparameters: lr={learning_rate}, gamma={gamma}, batch_size={batch_size}")
    
    def select_action(
        self,
        state: np.ndarray,
        explore: bool = True
    ) -> Tuple[int, float]:
        """
        Select action using epsilon-greedy policy
        
        Args:
            state: Current state (features)
            explore: Whether to use epsilon-greedy exploration
            
        Returns:
            Tuple of (action_index, q_value)
        """
        # Epsilon-greedy exploration
        if explore and np.random.random() < self.epsilon:
            action = np.random.randint(self.n_actions)
            q_value = 0.0
            return action, q_value
        
        # Exploitation: Select best action based on Q-values
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            action = q_values.argmax().item()
            q_value = q_values.max().item()
        
        return action, q_value
    
    def train_step(self) -> Optional[float]:
        """
        Perform one training step using experience replay
        
        Returns:
            Loss value or None if not enough experiences
        """
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # Sample batch from replay buffer
        experiences = self.replay_buffer.sample(self.batch_size)
        
        # Unpack batch
        states = torch.FloatTensor([e.state for e in experiences]).to(self.device)
        actions = torch.LongTensor([e.action for e in experiences]).to(self.device)
        rewards = torch.FloatTensor([e.reward for e in experiences]).to(self.device)
        next_states = torch.FloatTensor([e.next_state for e in experiences]).to(self.device)
        dones = torch.FloatTensor([e.done for e in experiences]).to(self.device)
        
        # Compute current Q-values
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Compute target Q-values using target network (Double DQN)
        with torch.no_grad():
            # Use policy network to select actions
            next_actions = self.policy_net(next_states).argmax(1)
            # Use target network to evaluate selected actions
            next_q_values = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))
        
        # Compute loss (Huber loss is more robust than MSE)
        loss = F.smooth_l1_loss(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def train(
        self,
        features_df: pd.DataFrame,
        returns_series: pd.Series,
        n_episodes: Optional[int] = None,
        verbose: bool = True
    ) -> Dict:
        """
        Train the DQN agent on historical data
        
        Args:
            features_df: DataFrame with features
            returns_series: Series with actual returns (aligned with features)
            n_episodes: Number of training episodes (default: length of data)
            verbose: Print progress
            
        Returns:
            Training metrics
        """
        logger.info(f"Training DQN agent on {len(features_df)} samples...")
        
        # Exclude OHLCV columns
        exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
        feature_cols = [col for col in features_df.columns if col not in exclude_cols]
        
        X = features_df[feature_cols].fillna(0).values
        returns = returns_series.values
        
        # Align features and returns
        if len(X) != len(returns):
            min_len = min(len(X), len(returns))
            X = X[:min_len]
            returns = returns[:min_len]
        
        # Normalize features for better neural network training
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_normalized = scaler.fit_transform(X)
        self.scaler = scaler  # Store for later use
        
        if n_episodes is None:
            n_episodes = len(X)
        
        # Training loop
        logger.info(f"  -> Starting DQN training loop ({n_episodes} episodes)...")
        
        losses = []
        episode_rewards = []
        
        for episode in range(n_episodes):
            # Get current state
            state = X_normalized[episode]
            actual_return = returns[episode]
            
            # Select action
            action_idx, q_value = self.select_action(state, explore=True)
            action = list(Action)[action_idx]
            
            # Calculate reward
            reward = self._calculate_reward(action, actual_return)
            
            # Get next state
            next_state = X_normalized[min(episode + 1, len(X) - 1)]
            done = (episode == len(X) - 1)
            
            # Store experience in replay buffer
            self.replay_buffer.push(state, action_idx, reward, next_state, done)
            
            # Train on batch
            loss = self.train_step()
            if loss is not None:
                losses.append(loss)
            
            # Track rewards
            episode_rewards.append(reward)
            self.cumulative_reward += reward
            
            # Update target network periodically
            if (episode + 1) % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
            
            # Decay epsilon
            if (episode + 1) % 10 == 0:
                self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
            
            # Log progress
            if verbose and (episode + 1) % 100 == 0:
                avg_loss = np.mean(losses[-100:]) if losses else 0
                avg_reward = np.mean(episode_rewards[-100:])
                avg_q = np.mean([q_value for _, q_value in 
                                [self.select_action(X_normalized[i], explore=False) 
                                 for i in range(max(0, episode-99), episode+1)]])
                
                logger.info(
                    f"  -> Episode {episode + 1}/{n_episodes}: "
                    f"Loss={avg_loss:.6f}, "
                    f"Avg Reward={avg_reward:.6f}, "
                    f"Avg Q-Value={avg_q:.4f}, "
                    f"Epsilon={self.epsilon:.4f}, "
                    f"Buffer={len(self.replay_buffer)}"
                )
            
            self.episode += 1
        
        # Store training history
        self.training_history['episodes'].extend(range(n_episodes))
        self.training_history['losses'].extend(losses)
        self.training_history['rewards'].extend(episode_rewards)
        
        # Calculate final metrics
        final_metrics = self._calculate_performance_metrics()
        
        logger.info("\n=== DQN Training Complete ===")
        logger.info(f"Total episodes: {n_episodes}")
        logger.info(f"Final epsilon: {self.epsilon:.4f}")
        logger.info(f"Replay buffer size: {len(self.replay_buffer)}")
        logger.info(f"Average loss: {np.mean(losses):.6f}")
        logger.info(f"Cumulative reward: {final_metrics['cumulative_reward']:.4f}")
        logger.info(f"Average reward: {final_metrics['average_reward']:.6f}")
        logger.info(f"Sharpe ratio: {final_metrics['sharpe_ratio']:.4f}")
        logger.info(f"Win rate: {final_metrics['win_rate']:.2%}")
        
        return final_metrics
    
    def predict(
        self,
        features: np.ndarray
    ) -> Tuple[str, float, float]:
        """
        Predict action for given features
        
        Args:
            features: Feature vector or matrix
            
        Returns:
            Tuple of (action_name, q_value, confidence)
        """
        # Handle single sample
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Normalize features if scaler exists
        if hasattr(self, 'scaler'):
            features = self.scaler.transform(features)
        
        # Get Q-values for all actions
        with torch.no_grad():
            state_tensor = torch.FloatTensor(features).to(self.device)
            q_values = self.policy_net(state_tensor)
            action_idx = q_values.argmax(1).item()
            max_q_value = q_values.max(1).values.item()
        
        # Get action enum
        action = list(Action)[action_idx]
        
        # Calculate confidence based on Q-value spread
        with torch.no_grad():
            q_values_np = q_values.cpu().numpy()[0]
            q_max = q_values_np.max()
            q_min = q_values_np.min()
            q_spread = q_max - q_min
            
            # Confidence: how much better is the best action compared to others
            if q_spread > 0:
                confidence = min(1.0, (q_max - q_values_np.mean()) / (q_spread + 1e-6))
            else:
                confidence = 0.33  # Equal Q-values = low confidence
        
        return action.name, float(max_q_value), float(confidence)
    
    def _calculate_reward(self, action: Action, actual_return: float) -> float:
        """
        Calculate reward based on action and actual return
        
        Args:
            action: Selected action
            actual_return: Actual price return
            
        Returns:
            Reward value
        """
        # Reward is return weighted by action direction
        if action == Action.LONG:
            # Positive return = good, negative return = bad
            reward = actual_return
        elif action == Action.SHORT:
            # Negative return = good, positive return = bad
            reward = -actual_return
        else:  # HOLD
            # Small penalty for holding (opportunity cost)
            # Small positive reward if market is flat
            reward = -0.0001 - abs(actual_return) * 0.1
        
        return reward
    
    def _calculate_performance_metrics(self) -> Dict:
        """
        Calculate performance metrics
        
        Returns:
            Dictionary of metrics
        """
        if len(self.episode_rewards) == 0:
            return {
                'total_episodes': 0,
                'cumulative_reward': 0,
                'average_reward': 0,
                'sharpe_ratio': 0,
                'win_rate': 0
            }
        
        rewards = np.array(self.episode_rewards)
        
        total_episodes = len(rewards)
        cumulative_reward = np.sum(rewards)
        average_reward = np.mean(rewards)
        std_reward = np.std(rewards)
        
        # Sharpe ratio (annualized, assuming daily rewards)
        sharpe_ratio = (average_reward / (std_reward + 1e-10)) * np.sqrt(252)
        
        # Win rate (% of positive rewards)
        win_rate = np.sum(rewards > 0) / len(rewards) if len(rewards) > 0 else 0
        
        return {
            'total_episodes': total_episodes,
            'cumulative_reward': round(cumulative_reward, 4),
            'average_reward': round(average_reward, 6),
            'std_reward': round(std_reward, 6),
            'sharpe_ratio': round(sharpe_ratio, 4),
            'win_rate': round(win_rate, 4),
            'epsilon': round(self.epsilon, 4),
            'buffer_size': len(self.replay_buffer)
        }
    
    def save(self, model_name: Optional[str] = None, checkpoint_dir: Optional[Path] = None):
        """
        Save DQN agent with checkpointing
        
        Args:
            model_name: Model name
            checkpoint_dir: Directory for checkpoints
        """
        if model_name is None:
            model_name = "dqn_agent_v1"
        
        model_path = get_model_path(model_name)
        
        # Save complete checkpoint
        checkpoint = {
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'episode': self.episode,
            'cumulative_reward': self.cumulative_reward,
            'training_history': self.training_history,
            'n_features': self.n_features,
            'scaler': self.scaler if hasattr(self, 'scaler') else None,
            'model_version': 'DQN-v1'
        }
        
        torch.save(checkpoint, model_path)
        logger.info(f"DQN agent checkpoint saved to {model_path}")
        
        # Save metrics as JSON
        metrics_path = get_model_path(f"{model_name}_metrics")
        with open(metrics_path, 'w') as f:
            metrics = self._calculate_performance_metrics()
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Training metrics saved to {metrics_path}")
    
    def load(self, model_name: Optional[str] = None):
        """
        Load DQN agent from checkpoint
        
        Args:
            model_name: Model name to load
        """
        if model_name is None:
            model_name = "dqn_agent_v1"
        
        model_path = get_model_path(model_name)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.episode = checkpoint['episode']
        self.cumulative_reward = checkpoint['cumulative_reward']
        self.training_history = checkpoint['training_history']
        
        if checkpoint.get('scaler') is not None:
            self.scaler = checkpoint['scaler']
        
        logger.info(f"DQN agent loaded from {model_path}")
        logger.info(f"Episode: {self.episode}, Epsilon: {self.epsilon:.4f}")
        logger.info(f"Cumulative reward: {self.cumulative_reward:.4f}")
    
    # ==================== HUMAN-IN-THE-LOOP FEEDBACK METHODS ====================
    
    def add_feedback(
        self,
        state: np.ndarray,
        action: str,
        feedback_type: str,
        next_state: Optional[np.ndarray] = None
    ) -> float:
        """
        Add user feedback to improve DQN agent
        
        Args:
            state: Feature vector when prediction was made
            action: Action that was predicted (LONG/SHORT/HOLD)
            feedback_type: User feedback (correct/incorrect/partially_correct)
            next_state: Next state (optional, uses current state if not provided)
            
        Returns:
            Reward value calculated from feedback
        """
        # Convert action string to int
        action_map = {'LONG': 0, 'SHORT': 1, 'HOLD': 2}
        action_int = action_map.get(action.upper())
        
        if action_int is None:
            logger.error(f"Invalid action: {action}")
            return 0.0
        
        # Calculate reward from feedback
        reward = self._calculate_feedback_reward(feedback_type)
        
        # Use current state as next_state if not provided
        if next_state is None:
            next_state = state.copy()
        
        # Add to replay buffer with high importance
        self.replay_buffer.push(state, action_int, reward, next_state, done=True)
        
        logger.info(f"Feedback added: action={action}, feedback={feedback_type}, reward={reward:.2f}")
        
        return reward
    
    def _calculate_feedback_reward(self, feedback_type: str) -> float:
        """
        Convert feedback type to reward value
        
        Args:
            feedback_type: Type of feedback
            
        Returns:
            Reward value
        """
        feedback_rewards = {
            'correct': 1.0,           # Strong positive reward
            'incorrect': -1.0,        # Strong negative reward
            'partially_correct': 0.5  # Moderate positive reward
        }
        
        reward = feedback_rewards.get(feedback_type.lower(), 0.0)
        
        if reward == 0.0:
            logger.warning(f"Unknown feedback type: {feedback_type}, using 0.0 reward")
        
        return reward
    
    def fine_tune_from_feedback(
        self,
        num_epochs: int = 10,
        learning_rate: float = 0.0001,
        batch_size: Optional[int] = None
    ) -> Dict:
        """
        Fine-tune DQN agent using collected feedback
        Performs targeted learning on feedback experiences
        
        Args:
            num_epochs: Number of training epochs
            learning_rate: Learning rate for fine-tuning (lower than initial)
            batch_size: Batch size (uses default if None)
            
        Returns:
            Dictionary with fine-tuning metrics
        """
        if len(self.replay_buffer) < 10:
            logger.warning(f"Not enough experiences for fine-tuning: {len(self.replay_buffer)}")
            return {'status': 'insufficient_data', 'buffer_size': len(self.replay_buffer)}
        
        # Use smaller batch size if specified
        if batch_size is None:
            batch_size = min(self.batch_size, len(self.replay_buffer))
        
        # Temporarily adjust learning rate for fine-tuning
        original_lr = self.optimizer.param_groups[0]['lr']
        self.optimizer.param_groups[0]['lr'] = learning_rate
        
        logger.info(f"Starting fine-tuning: {num_epochs} epochs, LR={learning_rate}, batch_size={batch_size}")
        
        total_loss = 0.0
        losses = []
        
        for epoch in range(num_epochs):
            # Sample batch from replay buffer
            if len(self.replay_buffer) < batch_size:
                batch_size = len(self.replay_buffer)
            
            experiences = self.replay_buffer.sample(batch_size)
            
            # Extract batch data
            states = torch.FloatTensor(np.array([e.state for e in experiences])).to(self.device)
            actions = torch.LongTensor([e.action for e in experiences]).to(self.device)
            rewards = torch.FloatTensor([e.reward for e in experiences]).to(self.device)
            next_states = torch.FloatTensor(np.array([e.next_state for e in experiences])).to(self.device)
            dones = torch.FloatTensor([e.done for e in experiences]).to(self.device)
            
            # Compute current Q-values
            current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            
            # Compute target Q-values using target network
            with torch.no_grad():
                next_q_values = self.target_net(next_states).max(1)[0]
                target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
            
            # Compute loss
            loss = F.mse_loss(current_q_values, target_q_values)
            
            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping to prevent instability
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            losses.append(loss.item())
            
            if (epoch + 1) % 5 == 0:
                logger.info(f"  Epoch {epoch + 1}/{num_epochs}: Loss={loss.item():.6f}")
        
        # Restore original learning rate
        self.optimizer.param_groups[0]['lr'] = original_lr
        
        avg_loss = total_loss / num_epochs
        
        logger.info(f"Fine-tuning complete: Avg Loss={avg_loss:.6f}")
        
        return {
            'status': 'success',
            'num_epochs': num_epochs,
            'avg_loss': round(avg_loss, 6),
            'final_loss': round(losses[-1], 6),
            'buffer_size': len(self.replay_buffer)
        }
    
    def save_feedback_memory(self, symbol: str, feedback_file: Path):
        """
        Save feedback experiences to persistent storage
        
        Args:
            symbol: Stock symbol
            feedback_file: Path to feedback memory JSON file
        """
        try:
            # Load existing feedback if file exists
            if feedback_file.exists():
                with open(feedback_file, 'r') as f:
                    feedback_data = json.load(f)
            else:
                feedback_data = {}
            
            # Extract recent feedback experiences (last 100)
            recent_experiences = list(self.replay_buffer.buffer)[-100:]
            
            # Convert to serializable format
            symbol_feedback = []
            for exp in recent_experiences:
                symbol_feedback.append({
                    'state': exp.state.tolist() if isinstance(exp.state, np.ndarray) else exp.state,
                    'action': int(exp.action),
                    'reward': float(exp.reward),
                    'done': bool(exp.done)
                })
            
            # Update feedback data for this symbol
            feedback_data[symbol] = symbol_feedback
            
            # Save to file
            feedback_file.parent.mkdir(parents=True, exist_ok=True)
            with open(feedback_file, 'w') as f:
                json.dump(feedback_data, f, indent=2)
            
            logger.info(f"Feedback memory saved to {feedback_file} ({len(symbol_feedback)} experiences)")
            
        except Exception as e:
            logger.error(f"Error saving feedback memory: {e}")
    
    def load_feedback_memory(self, symbol: str, feedback_file: Path):
        """
        Load feedback experiences from persistent storage
        
        Args:
            symbol: Stock symbol
            feedback_file: Path to feedback memory JSON file
        """
        try:
            if not feedback_file.exists():
                logger.info(f"No feedback memory found at {feedback_file}")
                return
            
            with open(feedback_file, 'r') as f:
                feedback_data = json.load(f)
            
            if symbol not in feedback_data:
                logger.info(f"No feedback found for {symbol}")
                return
            
            # Load experiences back into replay buffer
            symbol_feedback = feedback_data[symbol]
            loaded_count = 0
            
            for exp_data in symbol_feedback:
                state = np.array(exp_data['state'])
                action = exp_data['action']
                reward = exp_data['reward']
                next_state = state.copy()  # Use same state as next_state
                done = exp_data.get('done', True)
                
                self.replay_buffer.push(state, action, reward, next_state, done)
                loaded_count += 1
            
            logger.info(f"Loaded {loaded_count} feedback experiences for {symbol}")
            
        except Exception as e:
            logger.error(f"Error loading feedback memory: {e}")
    
    # ============================================================================
    
    def get_performance_metrics(self) -> Dict:
        """Get current performance metrics"""
        return self._calculate_performance_metrics()
    
    def explain_decision(
        self,
        features: np.ndarray,
        feature_names: List[str],
        top_k: int = 5
    ) -> str:
        """
        Generate explanation for the decision using Q-values
        
        Args:
            features: Feature vector
            feature_names: List of feature names
            top_k: Number of top features to highlight
            
        Returns:
            Explanation string
        """
        # Normalize features
        if hasattr(self, 'scaler'):
            features_normalized = self.scaler.transform(features.reshape(1, -1))[0]
        else:
            features_normalized = features
        
        # Get Q-values for all actions
        with torch.no_grad():
            state_tensor = torch.FloatTensor(features_normalized).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor).cpu().numpy()[0]
        
        # Build explanation
        action_names = ['LONG', 'SHORT', 'HOLD']
        q_explanations = [f"{name}={q:.3f}" for name, q in zip(action_names, q_values)]
        
        # Get top features by absolute value
        top_indices = np.argsort(np.abs(features))[-top_k:][::-1]
        feature_explanations = []
        
        for idx in top_indices:
            fname = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
            fval = features[idx]
            
            # Simplify feature names
            if 'RSI' in fname:
                if fval < 30:
                    feature_explanations.append(f"RSI oversold ({fval:.1f})")
                elif fval > 70:
                    feature_explanations.append(f"RSI overbought ({fval:.1f})")
            elif 'MACD_hist' in fname:
                feature_explanations.append("MACD bullish" if fval > 0 else "MACD bearish")
            elif 'ADX' in fname and fval > 25:
                feature_explanations.append(f"Strong trend (ADX={fval:.1f})")
        
        q_str = " | ".join(q_explanations)
        feat_str = " + ".join(feature_explanations) if feature_explanations else "Neutral indicators"
        
        return f"Q-values: {q_str} | {feat_str}"


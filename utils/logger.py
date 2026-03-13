import os
import logging
from typing import Optional

try:
    import wandb
except ImportError:
    wandb = None

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


class ExperimentLogger:
    """
    A unified logger that handles console logging, file logging, 
    and experiment tracking (WandB, TensorBoard).
    """

    def __init__(
        self,
        exp_name: str,
        log_dir: str = "logs",
        use_wandb: bool = False,
        use_tensorboard: bool = True,
        config: Optional[dict] = None,
    ):
        self.exp_name = exp_name
        self.log_dir = os.path.join(log_dir, exp_name)
        os.makedirs(self.log_dir, exist_ok=True)

        # Standard Python Logger
        self.logger = logging.getLogger(exp_name)
        self.logger.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        
        # File Handler
        fh = logging.FileHandler(os.path.join(self.log_dir, "experiment.log"))
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)
        
        # Console Handler
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        self.logger.addHandler(sh)

        # Experiment Trackers
        self.use_wandb = use_wandb and wandb is not None
        self.use_tensorboard = use_tensorboard and SummaryWriter is not None

        if self.use_wandb:
            wandb.init(project="AnomalyAudioNet", name=exp_name, config=config)
            
        if self.use_tensorboard:
            self.tb_writer = SummaryWriter(log_dir=self.log_dir)

    def log_info(self, message: str):
        """Log info message to standard logger."""
        self.logger.info(message)

    def log_warning(self, message: str):
        """Log warning message to standard logger."""
        self.logger.warning(message)

    def log_error(self, message: str):
        """Log error message to standard logger."""
        self.logger.error(message)

    def log_metrics(self, metrics: dict, step: int):
        """Log metrics to active experiment trackers."""
        if self.use_tensorboard:
            for k, v in metrics.items():
                self.tb_writer.add_scalar(k, v, step)
                
        if self.use_wandb:
            wandb.log(metrics, step=step)

    def close(self):
        """Close loggers."""
        if self.use_tensorboard:
            self.tb_writer.close()
        if self.use_wandb:
            wandb.finish()

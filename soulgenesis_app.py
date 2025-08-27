# soulgenesis_pro_max.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
import time
from PIL import Image
import io
import base64

# Set page config
st.set_page_config(
    page_title="SoulGenesis Pro Max - AI Image Compression",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        color: #6c5ce7;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 700;
    }
    .metric-box {
        background: linear-gradient(135deg, #2d3436, #636e72);
        padding: 1.2rem;
        border-radius: 12px;
        margin: 0.8rem 0;
        border: 1px solid #4a5568;
    }
    .upload-box {
        border: 2px dashed #6c5ce7;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Model that can handle different sizes
class FlexibleEncoder(nn.Module):
    def __init__(self, soul_dim=256, in_channels=3):
        super().__init__()
        self.conv_net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.ReLU(),
        )
        # Dynamic linear layer - we'll compute the size
        self.soul_dim = soul_dim
        
    def forward(self, x):
        x = self.conv_net(x)
        x = x.view(x.size(0), -1)
        
        # Dynamic linear layer based on input size
        linear = nn.Linear(x.size(1), self.soul_dim).to(x.device)
        return linear(x)

class FlexibleDecoder(nn.Module):
    def __init__(self, soul_dim=256, out_channels=3, target_size=32):
        super().__init__()
        self.target_size = target_size
        self.soul_dim = soul_dim
        
        # Start with 2x2 and upscale to target size
        self.fc = nn.Linear(soul_dim, 256 * 2 * 2)
        
        # Calculate number of upscale steps needed
        self.upscale_steps = int(np.log2(target_size) - 1)  # 2→4→8→16→32, etc.
        
        self.deconv_net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, out_channels, 4, stride=2, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 256, 2, 2)
        return self.deconv_net(x)

class FlexibleSoulGenesis(nn.Module):
    def __init__(self, soul_dim=256, img_size=32):
        super().__init__()
        self.encoder = FlexibleEncoder(soul_dim)
        self.decoder = FlexibleDecoder(soul_dim, target_size=img_size)
    
    def forward(self, x):
        soul_seed = self.encoder(x)
        reconstructed = self.decoder(soul_seed)
        return reconstructed, soul_seed

# Image processing utilities
def pil_to_tensor(pil_img, target_size=32):
    """Convert PIL image to tensor"""
    pil_img = pil_img.resize((target_size, target_size))
    img_array = np.array(pil_img).astype(np.float32)
    
    if len(img_array.shape) == 2:  # Grayscale
        img_array = np.stack([img_array] * 3, axis=0)
    else:  # RGB
        img_array = img_array.transpose(2, 0, 1)  # HWC to CHW
    
    # Normalize to [0, 1]
    img_array = img_array / 255.0
    return torch.tensor(img_array).unsqueeze(0)  # Add batch dimension

def tensor_to_pil(tensor):
    """Convert tensor to PIL image"""
    tensor = tensor.squeeze(0).detach().cpu()
    if tensor.dim() == 3 and tensor.size(0) == 3:
        tensor = tensor.permute(1, 2, 0)  # CHW to HWC
    
    img_array = (tensor.numpy() * 255).astype(np.uint8)
    return Image.fromarray(img_array)

def get_image_download_link(img, filename="reconstructed.png"):
    """Generate download link for image"""
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f'<a href="data:image/png;base64,{img_str}" download="{filename}">Download Reconstructed Image</a>'

# Training function
def train_flexible_model(model, train_loader, epochs, lr, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_losses = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        for imgs, _ in train_loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()
            recon, _ = model(imgs)
            
            loss = F.l1_loss(recon, imgs)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * imgs.size(0)
        
        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)
        
        progress = (epoch + 1) / epochs
        progress_bar.progress(progress)
        status_text.text(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}")
        
        time.sleep(0.1)
    
    return train_losses

def main():
    st.markdown('<h1 class="main-header">🚀 SoulGenesis Pro Max</h1>', unsafe_allow_html=True)
    st.markdown('<h3 style="text-align: center; color: #a29bfe;">Upload • Compress • Download</h3>', unsafe_allow_html=True)
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.subheader("Model Settings")
        soul_dim = st.slider("Soul Seed Size", 128, 512, 256)
        img_size = st.selectbox("Image Size", [32, 64, 128], index=0)
        
        st.subheader("Training Settings")
        epochs = st.slider("Training Epochs", 5, 20, 10)
        batch_size = st.slider("Batch Size", 8, 32, 16)
        
        st.subheader("Compression Mode")
        mode = st.radio("Choose mode:", ["Train on Samples", "Use Pre-trained", "Upload Custom Image"])
        
        st.markdown("---")
        st.info("💡 For best results:\n- Start with 32x32\n- Use 256 soul dimension\n- Train for 10+ epochs")
    
    device = "cpu"
    
    # Main content
    if mode == "Upload Custom Image":
        st.markdown("---")
        st.markdown("### 📤 Upload Your Image")
        
        uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])
        
        if uploaded_file is not None:
            # Load and display uploaded image
            pil_image = Image.open(uploaded_file).convert("RGB")
            st.image(pil_image, caption="Original Uploaded Image", use_column_width=True)
            
            # Convert to tensor
            input_tensor = pil_to_tensor(pil_image, target_size=img_size)
            
            # Initialize model
            model = FlexibleSoulGenesis(soul_dim=soul_dim, img_size=img_size).to(device)
            
            # Train on this single image
            st.info("🔄 Training model on your image...")
            fake_dataset = [input_tensor] * 100  # Create multiple copies for training
            train_loader = DataLoader(fake_dataset, batch_size=1, shuffle=True)
            
            with st.spinner("Training in progress..."):
                train_losses = train_flexible_model(model, train_loader, min(epochs, 15), 1e-3, device)
            
            # Reconstruct
            model.eval()
            with torch.no_grad():
                recon_tensor, soul_seed = model(input_tensor)
                recon_pil = tensor_to_pil(recon_tensor)
            
            # Display results
            col1, col2 = st.columns(2)
            with col1:
                st.image(pil_image.resize((img_size, img_size)), caption="Original (resized)", use_column_width=True)
            with col2:
                st.image(recon_pil, caption="Reconstructed", use_column_width=True)
            
            # Calculate metrics
            loss = F.l1_loss(recon_tensor, input_tensor).item()
            st.success(f"✅ Reconstruction complete! Error: {loss:.4f}")
            
            # Download link
            st.markdown(get_image_download_link(recon_pil), unsafe_allow_html=True)
            
            # Soul seed info
            with st.expander("🔮 Soul Seed Information"):
                st.write(f"Soul seed shape: {soul_seed.shape}")
                st.write(f"Soul seed values: {soul_seed[0][:10].tolist()}...")
                st.write(f"Compression ratio: {img_size*img_size*3/soul_dim:.1f}:1")
    
    else:  # Training mode
        # Create dataset
        class TrainingDataset(Dataset):
            def __init__(self, num_samples=200, img_size=32):
                self.img_size = img_size
                self.data = self._generate_images(num_samples)
            
            def _generate_images(self, num_samples):
                images = []
                for i in range(num_samples):
                    img = np.zeros((3, self.img_size, self.img_size), dtype=np.float32)
                    
                    # Various patterns
                    if i % 6 == 0:  # Gradient
                        for row in range(self.img_size):
                            img[0, row, :] = row / self.img_size
                    elif i % 6 == 1:  # Square
                        size = self.img_size // 2
                        start = self.img_size // 4
                        img[1, start:start+size, start:start+size] = 1.0
                    elif i % 6 == 2:  # Circle
                        center = self.img_size // 2
                        for row in range(self.img_size):
                            for col in range(self.img_size):
                                if (row - center)**2 + (col - center)**2 < (self.img_size//4)**2:
                                    img[2, row, col] = 1.0
                    elif i % 6 == 3:  # Checkerboard
                        square_size = self.img_size // 4
                        for row in range(self.img_size):
                            for col in range(self.img_size):
                                if (row // square_size + col // square_size) % 2 == 0:
                                    img[0, row, col] = 1.0
                                    img[1, row, col] = 1.0
                    else:  # Mixed patterns
                        for row in range(self.img_size):
                            img[0, row, row] = 1.0
                            img[2, row, self.img_size - row - 1] = 1.0
                    
                    images.append(img)
                
                return torch.tensor(images)
            
            def __len__(self):
                return len(self.data)
            
            def __getitem__(self, idx):
                return self.data[idx], 0
        
        dataset = TrainingDataset(img_size=img_size)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        model = FlexibleSoulGenesis(soul_dim=soul_dim, img_size=img_size).to(device)
        
        # Display info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Input Size", f"{img_size}×{img_size}×3")
            st.metric("Input Values", f"{img_size*img_size*3:,}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Soul Seed Size", f"{soul_dim}")
            st.metric("Compression Ratio", f"{img_size*img_size*3/soul_dim:.1f}:1")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Max Possible Size", "128×128")
            st.metric("Recommended Size", "32×32 or 64×64")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Sample images
        st.write("**Sample Training Images:**")
        sample_images = dataset.data[:12].permute(0, 2, 3, 1).numpy()
        cols = st.columns(6)
        for i in range(min(12, len(sample_images))):
            with cols[i % 6]:
                st.image(sample_images[i], use_column_width=True)
        
        # Training
        if st.button("🚀 Start Training", type="primary"):
            with st.spinner("Training flexible model..."):
                train_losses = train_flexible_model(model, train_loader, epochs, 1e-3, device)
            
            st.success(f"✅ Training complete! Final loss: {train_losses[-1]:.4f}")
            
            # Test reconstruction
            model.eval()
            with torch.no_grad():
                test_imgs = dataset.data[:4].to(device)
                recons, _ = model(test_imgs)
                
                st.write("**Reconstruction Results:**")
                cols = st.columns(4)
                for i in range(4):
                    with cols[i]:
                        orig = test_imgs[i].cpu().permute(1, 2, 0).numpy()
                        recon = recons[i].cpu().permute(1, 2, 0).numpy()
                        
                        st.image(orig, caption="Original", use_column_width=True)
                        st.image(recon, caption="Reconstructed", use_column_width=True)
                        
                        loss = F.l1_loss(recons[i:i+1], test_imgs[i:i+1]).item()
                        st.caption(f"Error: {loss:.4f}")
            
            if train_losses[-1] < 0.1:
                st.balloons()

    # Maximum size information
    st.markdown("---")
    st.markdown("### 📏 Maximum Image Size Guide")
    
    col1, col2 = st.columns(2)
    with col1:
        st.info("""
        **Current Limits (CPU/Streamlit):**
        - **32×32**: Fast training (~30 sec)
        - **64×64**: Moderate (~2-3 min)  
        - **128×128**: Slow (~5-10 min)
        - **256×256**: Very slow (not recommended)
        
        **For larger images:**
        - Use GPU acceleration
        - Reduce soul seed size
        - Train for fewer epochs
        """)
    
    with col2:
        st.success("""
        **Recommended Workflow:**
        1. Start with 32×32 to test
        2. Move to 64×64 for better quality
        3. Use 128×128 for final results
        4. Upload custom images for personal use
        
        **Quality vs Speed:**
        - Smaller = faster training
        - Larger = better quality
        - Balance based on your needs
        """)

if __name__ == "__main__":
    main()
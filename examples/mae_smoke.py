import torch

from models.multimodal_mae import build_heatmap_mae


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    image_sizes = {
        'front': (128, 64),
        'bird': (128, 128),
        'side': (128, 64),
        'doppler': (128, 128),
    }
    patch_sizes = {
        'front': (16, 8),
        'bird': (16, 16),
        'side': (16, 8),
        'doppler': (16, 16),
    }
    model = build_heatmap_mae({
        'embed_dim': 64,
        'decoder_embed_dim': 64,
        'num_heads': 4,
        'num_layers': 1,
        'num_decoder_layers': 1,
        'mlp_dim': 128,
        'mask_ratio': 0.75,
        'img_sizes': image_sizes,
        'patch_sizes': patch_sizes,
    }).eval()
    batch = {view: torch.rand(2, *size) for view, size in image_sizes.items()}
    with torch.no_grad():
        loss, modality_losses, masks = model(batch)
    if not torch.isfinite(loss):
        raise RuntimeError('Expected a finite reconstruction loss')
    print(f'Synthetic reconstruction loss: {loss.item():.6f}')
    for view, value in modality_losses.items():
        print(f'{view:>7}  loss={value.item():.6f}  mask={tuple(masks[view].shape)}')


if __name__ == '__main__':
    main()

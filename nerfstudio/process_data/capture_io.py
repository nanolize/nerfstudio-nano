import json


def write_transforms(output_dir, document):
    with (output_dir / 'transforms.json').open('w', encoding='utf-8') as stream:
        json.dump(document, stream, indent=4)


def pose_summary(skipped, count):
    messages = []
    if skipped:
        messages.append(f'{skipped} image skipped because it was missing its camera pose.' if skipped == 1 else f'{skipped} images were skipped because they were missing camera poses.')
    return messages + [f'Final dataset is {count} frames.']


def sampling_summary(count, total, limit, markup=False):
    if limit > 0 and count != total:
        option = '[yellow]--max_dataset_size[/yellow]' if markup else '--max_dataset_size'
        return [f'Started with {count} images out of {total} total',
                f'To change the size of the dataset add the argument {option} to larger than the current value ({limit}), or -1 to use all images.']
    return [f'Started with {count} images']

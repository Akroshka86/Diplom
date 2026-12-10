"""USER-EXECUTED training diagnostic, not part of the safe unit-test suite."""
from .run import parser, execute
from .common import configuration


def main():
    p = parser()
    p.description = __doc__
    p.add_argument('--size', type=int)
    args = p.parse_args()
    if args.selection or args.stage == 'outer':
        p.error('Overfit is a resubstitution diagnostic, never outer evaluation')
    fields = ('architecture', 'features', 'context', 'pooling', 'mode', 'amp')
    config = configuration(args.config, **{f: getattr(args, f) for f in fields})
    config.update(experiment='overfit', overfit_size=args.size or config['overfit_size'])
    if not args.config:
        config.update(dropout=0., weight_decay=0., balance='none', scheduler='none')
    execute(config, args.fold, args.seed, 'overfit', args.device, args.require_cuda, args.resume)


if __name__ == '__main__':
    main()

# Script for figure showing the WOA data processing

from datetime import datetime, timedelta

import gsw
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.colors as mcolors

import analysis_mooring_time_series as mtsa


def open_mooring_profiles_data():
    """
    This is a bit of a 'brittle' function dedicated to simply
    opening the CTD casts taken during the mooring Deployment/pickup,
    which we use in an extended/supplementary figure.
    """

    print("Beginning to open the CTD data")

    # This function requires the matlab engine package, installed using
    # python -m pip install matlabengine==9.13.1
    # Requires MATLAB/R2022b and gcc/12.1.0 to be loaded
    try:
        import matlab.engine
        eng = matlab.engine.start_matlab()
    except:  # idk the type of error, sorry Flake8
        print("Failed to import matlab.engine")
        print("Check that you have loaded the following environment modules:")
        print("module load matlab/R2022b gcc/12.1.0")
        quit()

    # File path is saved in a text file to avoid publishing it to GitHub
    with open('../filepaths/mooring_filepath') as f:
        dirpath = f.readlines()[0][:-1]

    # Creating the full filepaths to the .mat files
    filepaths = {
        '124': dirpath + '/CTD/Profiles/117_1.mat',
        '129': dirpath + '/CTD/Profiles/dPS129_072_01.mat',
    }

    # == PS124 == #
    # Need different approaches for each cruise because diff data struct
    # fieldnames_124 = eng.fieldnames(CTD_124)  # <- example usage
    eng.workspace['CTD_124'] = eng.load(filepaths['124'])
    CTD_124 = eng.workspace['CTD_124']['S']
    unpack_var = lambda var: [i[0] for i in eng.getfield(CTD_124, var)]
    ds_124 = xr.Dataset(
        data_vars={
            "T": (["P"], unpack_var('TEMP'), {'units': 'deg C'}),
            "S": (["P"], unpack_var('SALT'), {'units': 'PSU'}),
        },
        coords={
            "P": (["P"], unpack_var('PRES'), {'units': 'dbar'}),
            "datetime": pd.to_datetime(eng.getfield(CTD_124, 'DATETIME')),
            "lon": (eng.getfield(CTD_124, 'LON')),
            "lat": (eng.getfield(CTD_124, 'LAT')),
        },
        attrs={
            "description": "CTD data for cruise PS124",
            "institute": (eng.getfield(CTD_124, 'INSTITUTE')),
            "institute_country": (eng.getfield(CTD_124, 'INST_COUNTRY')),
            "instrument": (eng.getfield(CTD_124, 'INSTRUMENT')),
            "instrument_serial_number": (eng.getfield(CTD_124, 'SN')),
            "ship": (eng.getfield(CTD_124, 'Ship')),
            "cruise": (eng.getfield(CTD_124, 'CRUISE')),
            "station": (eng.getfield(CTD_124, 'STATION ')),
            "water_depth": (str(eng.getfield(CTD_124, 'WATERDEPTH'))),
            },
    )

    # == PS129 == #
    # print(eng.fieldnames(md_129))
    eng.workspace['CTD_129'] = eng.load(filepaths['129'])
    md_129 = eng.workspace['CTD_129']['HDR']
    CTD_129 = eng.workspace['CTD_129']['DATA']
    CTD_129 = eng.table2struct(CTD_129, "ToScalar", True)  # Simplicity
    unpack_var = lambda var: [i[0] for i in eng.getfield(CTD_129, var)]
    ds_129 = xr.Dataset(
        data_vars={
            "T": (
                ["sensor", "P"],
                [unpack_var('TEMP0'), unpack_var('TEMP1')],
                {'units': 'deg C'}
            ),
            "S": (
                ["sensor", "P"],
                [unpack_var('SALP0'), unpack_var('SALP1')],
                {'units': 'PSU'}
            ),
        },
        coords={
            "sensor": ([0, 1]),
            "P": (["P"], unpack_var('PRES'), {'units': 'dbar'}),
            "datetime": pd.to_datetime(eng.getfield(md_129, 'DATETIME')),
            "lon": (eng.getfield(md_129, 'LON')),
            "lat": (eng.getfield(md_129, 'LAT')),
        },
        attrs={
            "description": "CTD data for cruise PS129",
            "institute": (eng.getfield(md_129, 'INSTITUTE')),
            "institute_country": (eng.getfield(md_129, 'INST_COUNTRY')),
            "instrument": (eng.getfield(md_129, 'INSTRUMENT')),
            "instrument_serial_number": (eng.getfield(md_129, 'SN')),
            "ship": (eng.getfield(md_129, 'SHIP')),
            "cruise": (eng.getfield(md_129, 'CRUISE')),
            "station": (eng.getfield(md_129, 'STATION ')),
            "water_depth": (str(eng.getfield(md_129, 'WDEPTH'))),
            },
    )

    # == Combining == #
    # Now that the datasets are created, we can combine them
    def make_vars(var):
        var = [
            ds_124[var].interp(P=ds_129['P']).values,
            ds_129[var].mean(dim='sensor').values
        ]
        return var

    def make_coords(coord):
        return [ds_124[coord].values, ds_129[coord].values]

    def make_attrs(attr):
        return 'PS124: '+ds_124.attrs[attr]+' PS129: '+ds_129.attrs[attr]
    ds = xr.Dataset(
        data_vars={
            "T": (["datetime", "P"], make_vars('T')),
            "S": (["datetime", "P"], make_vars('S')),
        },
        coords={
            "P": (["P"], ds_129['P'].values),
            "datetime": (["datetime"], make_coords('datetime')),
            "lon": (["datetime"], make_coords('lon')),
            "lat": (["datetime"], make_coords('lat')),
        },
        attrs={
            "description": "CTD data for cruises PS124 and PS129",
            "institute": make_attrs('institute'),
            "institute_country": make_attrs('institute_country'),
            "instrument": make_attrs('instrument'),
            "instrument_serial_number": make_attrs('instrument_serial_number'),
            "ship": make_attrs('ship'),
            "cruise": make_attrs('cruise'),
            "station": make_attrs('station'),
            "water_depth": make_attrs('water_depth'),
            },
    )

    print("Completed opening the CTD data")
    return ds


def plot_data_processing(casts_ds):
    """For creating Hovmoeller diagrams of the plume as well as
    streamfunctions showing the accross-lead view."""

    # IPCC-adjacent formatting according to ChatGPT
    mpl.rcParams.update({
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.minor.width': 0.6,
        'ytick.minor.width': 0.6,
        'xtick.major.size': 4,
        'ytick.major.size': 4,
        'xtick.minor.size': 2,
        'ytick.minor.size': 2,
        'axes.grid': False,
        'grid.linewidth': 0.5,
        'grid.color': '0.85',
        'lines.linewidth': 1.2,
        'lines.markersize': 4,
        'legend.frameon': False,
        'mathtext.default': 'regular',
        'svg.fonttype': 'none',
    })

    # Open the mooring data
    ds_uncorrected = mtsa.open_mooring_data()

    # Note we want means of the first and last *complete* 24 hours
    # in the time series, so we drop instances where there are nans
    ds_uncorrected = ds_uncorrected.sel(depth=[-50, -125, -220])
    valid_times = ds_uncorrected['T'].notnull().all(dim='depth')
    ds_uncorrected = ds_uncorrected.sel(time=valid_times)

    # Add depth to the cast data
    casts_ds['P'] = gsw.z_from_p(casts_ds['P'], -69.0005)
    casts_ds = casts_ds.rename({'P': 'z'})

    # Initialise the plot
    cm = 1/2.54  # Inches to centimeters (since mpl uses inches)
    layout = [['a1', 'a2']]
    fig, ad = plt.subplot_mosaic(layout)
    ax1, ax2 = ad['a1'], ad['a2']
    fig.set_figwidth(9*cm)
    fig.set_figheight(9*cm)

    # Plot the casts
    Deployment_time = np.datetime64("2021-03-24T06:24:22.000000000")
    recovery_time = np.datetime64("2022-04-07T13:56:43.000000000")
    Deployment_time_dt_obj = Deployment_time.astype('M8[ms]').tolist()
    recovery_time_dt_obj = recovery_time.astype('M8[ms]').tolist()
    Deployment_time_dt_obj_formatted_str = Deployment_time_dt_obj.strftime(
        "%d %b %Y %H:%M")
    recovery_time_dt_obj_formatted_str = recovery_time_dt_obj.strftime(
        "%d %b %Y %H:%M")
    print("The Deployment cast was: " + Deployment_time_dt_obj_formatted_str)
    print("The recovery cast was: " + recovery_time_dt_obj_formatted_str)
    Deployment_S = casts_ds['S'].sel(datetime=Deployment_time)
    Deployment_S.plot(
        y='z', ax=ax1, c='k', label="Deployment\ncast")
    recovery_S = casts_ds['S'].sel(datetime=recovery_time)
    recovery_S.plot(
        y='z', ax=ax2, c='k', label="Recovery\ncast")

    # Plot the uncorrected salinities
    start_time = ds_uncorrected['time'].isel(time=0)
    start_formatted_str = pd.to_datetime(start_time.item()).strftime(
        "%-d %b %Y %H:%M")
    end_time = ds_uncorrected['time'].isel(time=-1)
    end_formatted_str = pd.to_datetime(end_time.item()).strftime(
        "%-d %b %Y %H:%M")
    print("The mooring data is the mean for 24 hours after: ")
    print(start_formatted_str)
    print("The mooring data is the mean for 24 hours before: ")
    print(end_formatted_str)
    uncorrected_S_Deployment = ds_uncorrected.sel(
        depth=[-50, -125, -220],
        time=slice(start_time, start_time + np.timedelta64(1, "D"))
        ).mean("time")
    uncorrected_S_Deployment.plot.scatter(
        x='S', y='depth', ax=ax1, c='r', s=12, zorder=100, edgecolors='r',
        label="Mooring\nunprocessed")
    uncorrected_S_recovery = ds_uncorrected.sel(
        depth=[-50, -125, -220],
        time=slice(end_time - np.timedelta64(1, "D"), end_time)
        ).mean("time")
    uncorrected_S_recovery.plot.scatter(
        x='S', y='depth', ax=ax2, c='r', s=12, zorder=100, edgecolors='r',
        label="Mooring\nunprocessed")

    # Plot the corrected salinities
    ds_corrected = mtsa.correct_mooring_salinities(ds_uncorrected)
    corrected_S_Deployment = ds_corrected.sel(
        depth=[-50, -125, -220],
        time=slice(start_time, start_time + np.timedelta64(1, "D"))
        ).mean("time")
    corrected_S_Deployment.plot.scatter(
        x='S', y='depth', ax=ax1, c='b', s=20, marker='X', zorder=100,
        edgecolors='b', label="Mooring\nprocessed")
    corrected_S_recovery = ds_corrected.sel(
        depth=[-50, -125, -220],
        time=slice(end_time - np.timedelta64(1, "D"), end_time)
        ).mean("time")
    corrected_S_recovery.plot.scatter(
        x='S', y='depth', ax=ax2, c='b', s=20, marker='X', zorder=100,
        edgecolors='b', label="Mooring\nprocessed")

    # Handling formatting etc.
    axes = [ax1, ax2]
    for ax in axes:
        ax.set_yticks([0, -50, -125, -220, -396])
        ax.set_ylabel("")
        ax.set_yticklabels([])
        ax.set_title("")
        ax.set_xlabel("Salinity (PSU)", size=8)
        ax.tick_params(axis='both', labelsize=8)
        ax.yaxis.grid()
        ax.set_ylim(-396, 0)
    ax1.set_yticklabels(['0 m', '50 m', '125 m', '220 m', '396 m'], fontsize=8)
    ax2.set_yticklabels(['', '', '', '', ''], fontsize=8)

    # Legends
    ax1.legend(
        loc='lower left', fontsize=8, frameon=False,
        handletextpad=0.5, labelspacing=0.5, handlelength=1)
    ax2.legend(
        loc='lower left', fontsize=8, frameon=False,
        handletextpad=0.5, labelspacing=0.5, handlelength=1)

    # Titles
    ax1.set_title("(a) Deployment\nlate March 2021", size=8)
    ax2.set_title("(b) Recovery\nearly April 2022", size=8)

    # Save
    plt.subplots_adjust(
        hspace=0.4, wspace=0.2, top=0.9, left=0.17, right=0.93, bottom=0.13)
    plt.savefig("figures/figure_data_processing.svg", transparent=False)
    plt.savefig("figures/figure_data_processing.png", dpi=300)
    plt.clf()


if __name__ == "__main__":
    ds = open_mooring_profiles_data()
    plot_data_processing(ds)
